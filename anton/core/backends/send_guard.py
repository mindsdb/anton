"""Stops what a scratchpad cell sends outside this computer without its card.

The host reads a cell's code before it runs and asks about each send it finds
(`write_check`, scope "outside"). This guard is the second net, inside the
pad's own process: it sees each request, email, message and program as it
leaves, and refuses one that isn't known to only read (`known_reads`) unless
the cell's card named it. It only refuses. It never asks and never runs a cell
again, since a cell run twice could send its first message twice.

It stays on after the user allows a card, and lets out what the card named
(`_is_named`) and nothing else. Only a card for the whole step turns it off.

A connection by itself is free, so checking a port or a certificate and
reading a server's greeting work. What is judged is the first thing sent on
it: a request by its method, address and body, and any other message by the
library that sends it. A client in `known_clients.CLIENT_READS` is let through
where the step calls it, since the host's check judges its calls. So is any
library on a line where the check knows that its call only reads (`ReadCall`).

Each program a cell starts is judged by its command (`launch_sends`), and
starts without the saved connections' credentials (`DS_*`) but for the ones
the host names. A Python among them runs this guard too, whoever starts it
(`child_guard/sitecustomize.py`, which calls `begin_program`).

What it doesn't see: a library that opens its connection in C (pycurl, gRPC,
libpq), what a library says on sockets of its own (uvloop, gevent) but for a
request, and a Python started with `-I`, `-S` or `-E`.

The host sends a `CellGuard` with each cell, and the boot calls `begin_cell`.
A cell sent without one runs with no guard. The module uses the standard
library alone and runs on Python 3.9, since a step's program may.
"""

from __future__ import annotations

import builtins
import contextlib
import errno
import functools
import importlib.util
import json
import os
import re
import sys
import weakref
from _thread import _local as ThreadLocal
from _thread import get_ident
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from types import CodeType, FrameType, ModuleType, SimpleNamespace
from typing import Any, NoReturn
from urllib.parse import parse_qsl, unquote, urljoin, urlsplit

from anton.core.backends.wire import CELL_FILENAME
from anton.core.utils.known_clients import CLIENT_READS
from anton.core.utils.known_reads import (
    HOLE, BodyFields, aws_operation_reads, aws_statement, is_this_computer, request_only_reads,
)
from anton.core.utils.sender_programs import json_fields, launch_sends

_CREDENTIAL_PREFIX = "DS_"


@dataclass(frozen=True)
class NamedSend:
    """One send the user's card named, so an Allow lets it out: where it
    goes by, the lines of the step's own code that make it, and what it is.

    `route` is the card's (`write_check.SendRoute`, or "sql", "call" and
    "file" for a data change `write_check` names). `action` is an HTTP method,
    a library's method or a program's name, and `target` the address, with
    `HOLE` where the code picks a part, or the command line. `library` is the
    installed library whose method sends."""

    route: str
    action: str
    target: str
    library: str
    line: int
    end_line: int


@dataclass(frozen=True)
class ReadLaunch:
    """A place in the step's code that starts programs whose commands the
    check read whole (`write_check.CheckedLaunch`)."""

    line: int
    end_line: int
    programs: tuple[str, ...]
    credentials: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReadCall:
    """A call of an installed library's method that the check knows to only
    read (`write_check.CheckedRead`). Many a service reads by a request that
    looks like a write, so what the library sends from these lines goes out."""

    line: int
    end_line: int
    library: str


@dataclass(frozen=True)
class CellGuard:
    """What one step may send, as the host's check and its card decided.

    `sends` holds each send the card named, once the user allowed it. Any
    other send stays refused, so an Allow covers what the card showed and no
    more. `whole` is for a card that says it covers the whole step, as one
    does whose code the check couldn't read: the guard is then off."""

    whole: bool = False
    sends: tuple[NamedSend, ...] = ()
    launches: tuple[ReadLaunch, ...] = ()
    reads: tuple[ReadCall, ...] = ()

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str) -> CellGuard:
        """The guard `to_json` wrote. Text it didn't write allows nothing."""
        try:
            given = json.loads(text)
            return cls(
                whole=given.get("whole") is True,
                sends=tuple(NamedSend(**one) for one in given.get("sends", [])),
                launches=tuple(ReadLaunch(
                    line=one["line"], end_line=one["end_line"], programs=tuple(one["programs"]),
                    credentials=tuple(one["credentials"]),
                ) for one in given.get("launches", [])),
                reads=tuple(ReadCall(**one) for one in given.get("reads", [])),
            )
        except (ValueError, AttributeError, TypeError, KeyError):
            return cls()


class SendRefused(BaseException):
    """A send the guard stopped. Not an `Exception`, so neither a library's
    retry nor a cell's own `except Exception` hides it."""


class SendRefusedAsError(ConnectionRefusedError):
    """A send stopped where the code around it has to live through it: in a
    thread or a fork the step started, or in a library that reports its use
    as it is imported. A library's worker lives through a failed connection,
    and not through a `SendRefused`: its queue would never empty, and the
    step would wait for it."""

    def __str__(self) -> str:
        return str(self.strerror)


# ── Whose send it is ──────────────────────────────────────────────────────

@dataclass(eq=False)
class _Step:
    """One cell, or a whole program that a cell started (`program`)."""

    guard: CellGuard | None
    program: bool = False
    #: Where a connection that the card named leads, so what is said on it later goes too.
    opened: set[tuple[Any, ...]] = field(default_factory=set)
    codes: dict[int, CodeType] = field(default_factory=dict)
    #: The saved credentials its programs aren't given, with their values.
    withheld: Mapping[str, str] = field(default_factory=dict)
    #: Whether a program was started without some of them.
    started_without: bool = False
    #: The method and address that a server sent a request on to, on its own host (`_note_redirect`).
    sent_on: set[tuple[str, str]] = field(default_factory=set)
    #: The start script of an installed tool whose command the check cleared (`_installed_tool`).
    tool: str = ""

    @property
    def on(self) -> bool:
        return self.guard is not None and not self.guard.whole


@dataclass(frozen=True)
class _Trail:
    """Where a send comes from: what the stack shows, and what the stack
    showed where its thread or its task was started.

    `lines` are the step's own that lead to it, and `nearest` is the one that
    calls the libraries. `libraries` are the installed ones between the send
    and the code that called them, the outermost last, and `caller` is that
    code: the "step" or a program's own, one of the pad's helpers ("pad"), or
    "" where a library's own thread sends. `starters` are the libraries that
    started this thread, and `files` the files of the step's own code. With
    `worker`, it is a program that may send what its step may, and can't tell
    what line of the step handed it its work. With `importing`, a library runs
    this as it is imported, and with `reads_on`, the step's line only goes on
    to read what a library gave it, as a loop over a query does."""

    step: _Step | None
    lines: frozenset[int] = frozenset()
    nearest: int = 0
    libraries: tuple[str, ...] = ()
    caller: str = ""
    starters: tuple[str, ...] = ()
    files: frozenset[str] = frozenset()
    worker: bool = False
    importing: bool = False
    reads_on: bool = False

    def is_at(self, place: NamedSend | ReadLaunch | ReadCall) -> bool:
        """Whether one of the step's lines that lead here is among those of `place`."""
        return any(place.line <= line <= max(place.line, place.end_line) for line in self.lines)


@dataclass(frozen=True)
class _Refused:
    """A send that was stopped: whose it was, what it was, and how the agent goes on."""

    step: _Step | None
    what: str
    how: str


@dataclass
class _State:
    installed: bool = False
    pid: int = 0
    main_thread: int = 0
    #: The file of the pad's own loop, whose functions are the pad's helpers.
    boot: str = ""
    step: _Step | None = None
    #: What was refused and not told yet.
    untold: list[_Refused] = field(default_factory=list)
    #: Where a program of a step writes what it refused, since the step may keep its output to itself.
    notes: str = ""
    #: The names the process's own environment holds otherwise than `os.environ` does.
    changed: frozenset[str] = frozenset()
    #: The name each address was looked up by, for a refusal to say.
    hosts: dict[str, str] = field(default_factory=dict)


_state = _State()
#: What started the task under way, and the thread (`_run_carried`).
_task_trail: ContextVar[_Trail | None] = ContextVar("send_guard_trail", default=None)
_thread = ThreadLocal()
#: The verdict on the request under way: "" for one that may go, else what it
#: would send. It is refused where it reaches for the network, not where a
#: library is called, so a test that fakes the network below that library runs.
_request: ContextVar[str | None] = ContextVar("send_guard_request", default=None)
#: Set while a program that was judged is being started.
_starting: ContextVar[bool] = ContextVar("send_guard_starting", default=False)

_STDLIB = os.path.dirname(os.path.abspath(os.__file__))
_ANTON = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "")
_INSTALLED = re.compile(r"[\\/](site|dist)-packages[\\/]")
_NAMESPACES = frozenset({"google", "azure"})
#: Libraries that only hand on what the step's own code asks of a client, so its calls are still the check's to judge.
_HAND_ON = frozenset({"sqlalchemy", "sqlmodel", "flask_sqlalchemy", "pandas", "geopandas", "tenacity", "backoff", "joblib"})
#: Libraries that carry a request for whoever calls them, so a refusal names their caller.
_CARRIERS = frozenset({
    "requests", "urllib3", "httpx", "httpx2", "httpcore", "httpcore2", "aiohttp", "httplib2", "h11", "h2", "anyio", "trio",
    "botocore", "s3transfer", "websockets", "websocket", "wsproto",
})
#: The methods Python runs where a line reads on in an object it has, and calls nothing.
_READS_ON = frozenset({
    "__iter__", "__next__", "__aiter__", "__anext__", "__len__", "__bool__", "__contains__", "__getitem__", "__getattr__", "__get__",
})


@functools.lru_cache(maxsize=8192)
def _place_of(filename: str, module: str) -> str:
    """Whose code a file is: "python" for the standard library's, "step" for
    a step's or a program's own, else the installed library's import name.
    Anton's own counts with Python's, since who called it is what matters."""
    if filename == CELL_FILENAME:
        return "step"
    if filename.startswith(_ANTON):
        return "python"
    if filename.startswith("<"):
        # Code a library made as it ran, such as a dataclass's methods, belongs to that library.
        filename = "" if filename.startswith("<frozen ") else str(getattr(sys.modules.get(module), "__file__", None) or filename)
    client = max((name for name in CLIENT_READS if module == name or module.startswith(f"{name}.")), key=len, default="")
    if client:
        return client
    installed = _INSTALLED.search(filename)
    if installed:
        # A package that runs as the program itself (`python -m`) goes by its folder.
        parts = (module if module != "__main__" else re.sub(r"[\\/]", ".", filename[installed.end():])).split(".")
        return ".".join(parts[:3 if parts[0] in _NAMESPACES else 1])
    return "python" if not filename or filename.startswith(_STDLIB) else "step"


def _outermost_last(names: Iterable[str]) -> tuple[str, ...]:
    """Each name once, where it stands last."""
    return tuple(dict.fromkeys(reversed(list(names))))[::-1]


def _where() -> _Trail:
    """The trail of what the caller is about to do."""
    started = [t for t in (_task_trail.get(), getattr(_thread, "trail", None)) if t is not None]
    step = started[0].step if started else _state.step
    codes = step.codes if step is not None else {}
    lines, files, libraries, nearest, caller, in_loop, outside_loop = set(), set(), [], 0, "", False, ""
    importing, reads_on, called = False, False, ""
    frame: FrameType | None = sys._getframe(1)
    while frame is not None:
        code = frame.f_code
        if id(code) in codes:
            lines.add(frame.f_lineno)
            nearest = nearest or (0 if caller or in_loop else frame.f_lineno)
        if frame.f_globals is not globals():
            module = str(frame.f_globals.get("__name__") or "")
            place = "pad" if code.co_filename == _state.boot else _place_of(code.co_filename, module)
            if place in ("step", "pad"):
                if place == "step":
                    files.add(code.co_filename)
                if in_loop:
                    outside_loop = outside_loop or place
                elif not caller:
                    caller, reads_on = place, called in _READS_ON
            elif place != "python" and not caller and not in_loop:
                libraries.append(place)
                importing = importing or code.co_name == "<module>" and module != "__main__"
            elif code.co_name == "_run" and code.co_filename.endswith("events.py"):
                # Below this frame is whatever runs the event loop, not what made the task.
                in_loop = True
        called, frame = code.co_name, frame.f_back
    starters: tuple[str, ...] = ()
    for trail in started:
        if trail.step is step:
            lines |= trail.lines
            files |= trail.files
        if not caller:
            starters = _outermost_last((*starters, *trail.libraries))
            caller, nearest = trail.caller, trail.nearest
    return _Trail(step=step, lines=frozenset(lines), nearest=nearest, libraries=_outermost_last((*libraries, *starters)),
                  caller=caller or outside_loop, starters=starters, files=frozenset(files),
                  worker=os.getpid() != _state.pid or step is not None and step.program, importing=importing, reads_on=reads_on)


def _guarded() -> _Step | None:
    """The step the code under way belongs to, where its guard is on."""
    if _state.step is None:
        return None
    started = _task_trail.get() or getattr(_thread, "trail", None)
    step = started.step if started is not None else _state.step
    return step if step is not None and step.on else None


# ── What the card named ───────────────────────────────────────────────────

_HTTP_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})
#: What one import name brings to the stack besides itself.
_COMES_WITH = {"boto3": ("botocore", "s3transfer"), "aioboto3": ("aiobotocore", "botocore")}


def _plain_address(url: str) -> str:
    """An address without its query, its login, its scheme's own port or an
    end slash, so the one a card names fits the one a library sends to."""
    url = unquote(url.partition("?")[0].partition("#")[0])
    scheme, there, rest = url.partition("://")
    if not there:
        return url.rstrip("/")
    host, slash, path = rest.partition("/")
    host = host.rpartition("@")[2].lower()
    port = {"https": ":443", "http": ":80"}.get(scheme.lower(), "")
    if port and host.endswith(port):
        host = host[:-len(port)]
    return f"{scheme.lower()}://{host}{slash}{re.sub('/{2,}', '/', path.lstrip('/'))}".rstrip("/")


def _fits(named: str, url: str) -> bool:
    """Whether `url` is the address a card named, whose `HOLE` stands for any text."""
    named = _plain_address(named)
    if "://" not in named and not named.startswith(HOLE):
        named = HOLE + named  # The client holds the rest of the address.
    first, *rest = named.split(HOLE)
    url = _plain_address(url)
    if not rest:
        return url == first
    at = len(first)
    if not url.startswith(first):
        return False
    for part in rest[:-1]:
        found = url.find(part, at)
        if found < 0:
            return False
        at = found + len(part)
    return url.endswith(rest[-1]) and len(url) - len(rest[-1]) >= at


def _host_of(url: str) -> str:
    try:
        return urlsplit(url).hostname or ""
    except ValueError:
        return ""


def _package_named(library: str) -> str:
    """The installed package of the library a card named; "" where it named Python's own, as `Thread` or `submit`."""
    package = _place_of("/site-packages/", library) if library else ""
    module = sys.modules.get(package)
    file = getattr(module, "__file__", None) or ""
    if module is None or not file and hasattr(module, "__path__"):  # Not loaded, or a folder that several packages share.
        return package
    return "" if _place_of(file, package) == "python" else package


def _leads(package: str, libraries: Sequence[str]) -> bool:
    """Whether the package a card named is among the libraries that lead to a send."""
    named = (package, *_COMES_WITH.get(package, ()))
    return any(one.startswith(name) or name.startswith(f"{one}_") for one in libraries for name in named)


def _is_named(trail: _Trail, *, method: str = "", url: str = "", operation: str = "", message: bool = False) -> bool:
    """Whether the card the user allowed named this send. `message` is for a
    library that speaks a protocol of its own on a connection: its greeting
    and its goodbye leave from lines the card doesn't name, so naming one of
    its sends lets the library's messages out for this step."""
    step = trail.step
    if step is None or step.guard is None:
        return False
    # A library's own thread may outlive the step that started it, and send what a later step gave it.
    later = _state.step if trail.starters and _state.step is not step else None
    if later is not None and (not later.on or _is_named(
            replace(trail, step=later, lines=frozenset(), nearest=0), method=method, url=url, operation=operation, message=message)):
        return True
    for send in step.guard.sends:
        here = trail.worker or trail.is_at(send)
        if send.route == "http":
            if not url:
                named = here
            elif send.action.upper() in _HTTP_METHODS and send.action.upper() != method:
                named = False
            elif not re.sub(r"\A\w+://", "", send.target.partition("?")[0]).replace(HOLE, "").strip("/"):
                # A thread that outlives its step may be handed an address by a later one, which no card showed.
                named = here and step is _state.step
            else:
                named = _fits(send.target, url) or trail.is_at(send) and (method, _plain_address(url)) in step.sent_on
        elif send.route == "library":
            package = _package_named(send.library)
            named = here if not package else _leads(package, trail.libraries) and (
                here or message or _leads(package, trail.starters))
            # A library may hand out another one's objects, as `supabase` does, which the step then calls on that line.
            named = named or send.line <= trail.nearest <= send.end_line
            named = named and (not operation or _is_operation(send.action, operation, trail))
        elif send.route == "script":
            named = here or any(_is_file(name, send.target) for name in trail.files)
        elif send.route == "call":
            # A session holds a change until it commits, and a batch until it closes, on lines of their own.
            named = here or bool(send.library) and _leads(send.library, trail.libraries) or (
                operation == "BatchWriteItem" and re.search(r"\.(put|delete)_item\b", send.target) is not None)
        else:
            named = send.route != "program" and here
        if named:
            return True
    return False


def _opens(trail: _Trail) -> bool:
    """Whether a line that the card named opens this connection."""
    step = trail.step
    return step is not None and step.guard is not None and any(
        send.route == "socket" and trail.is_at(send) for send in step.guard.sends)


def _is_operation(action: str, operation: str, trail: _Trail) -> bool:
    """Whether an AWS operation (`StopInstances`) is the method a card named
    (`stop_instances`). boto3's own resources and transfers name theirs
    otherwise, as `upload_file` puts an object."""
    return "boto3" in trail.libraries or action.replace("_", "").lower() == operation.lower()


def _is_file(name: str, target: str) -> bool:
    ends = os.path.normpath(target).lstrip("." + os.sep)
    return bool(ends) and (name == target or os.path.normpath(name).endswith(os.sep + ends))


def _is_a_client_of_the_check(trail: _Trail) -> bool:
    """Whether the send comes from a client whose calls the host's check
    reads, called by the step itself. Where another library calls it, as a
    task queue does Redis, the check saw that library's call and not this."""
    clients = [i for i, name in enumerate(trail.libraries) if name in CLIENT_READS]
    return bool(clients) and set(trail.libraries[clients[-1] + 1:]) <= _HAND_ON


def _is_checked_read(trail: _Trail) -> bool:
    """Whether the check knows that what sends this only reads: a library's
    call, on the lines the host names or where the step reads on in what one
    gave it, or an installed tool's own command. A library that carries any
    request at all is left out, since each of its requests is judged."""
    step = trail.step
    if step is None or step.guard is None:
        return False
    # On Windows, the script is inside the tool's `.exe`.
    own = step.tool and all(name == step.tool or name.startswith(step.tool + os.sep) for name in trail.files)
    if own and not _CARRIERS.issuperset(trail.libraries):
        return True
    for read in step.guard.reads:
        package = _package_named(read.library)
        if (package and package not in _CARRIERS and package not in _COMES_WITH and _leads(package, trail.libraries)
                and (trail.worker or trail.reads_on or trail.is_at(read))):
            return True
    return False


# ── Refusing ──────────────────────────────────────────────────────────────

#: How the agent goes on, by what was refused.
_HOW_REQUEST = (
    "To send it, write the request in the step's own code, in a step with no mocked requests, with its method and address "
    "written out, as in requests.post(\"https://...\", json=...), or call the client's method by its name, as in "
    "s3.put_object(...), so the user's card can show it."
)
_HOW_MESSAGE = (
    "To go on, talk to that server through its plain client in the step's own code, as pymysql, redis or imaplib, with "
    "each statement or call written out. One that only reads then runs, and the user's card can show one that sends."
)
_HOW_EMAIL = "To send it, write the email in the step's own code with smtplib, so the user's card can show it."
_HOW_COMMAND = "To run it, write the whole command in the step's own code, so the user's card can show it."
_HOW_CREDENTIAL = (
    "Name the variable in the command itself, or make the call in the step's own Python, so the check can read what "
    "the credential is for."
)
_HOW_IMPORTED = "The library sends it by itself as it is imported, so nothing needs to be sent again."
_IN_THE_BACKGROUND = "A library made it in the background. If it only reports how the library is used, nothing needs to be sent again."


def _advice(how: str) -> str:
    return (f"Nothing went out with this send, but what the step did before it has happened. {how} "
            "Don't send it another way, and don't repeat what already went out.")


def _refuse(what: str, how: str = _HOW_REQUEST) -> NoReturn:
    trail = _where()
    step = trail.step
    if trail.importing:
        how = _HOW_IMPORTED
    elif not _CARRIERS.issuperset(trail.starters):
        how = f"{_IN_THE_BACKGROUND} {how}"
    message = (f"Not sent: {what}. The check that reads a step before it runs didn't see this send, so the user wasn't "
               f"asked about it. {_advice(how)}")
    program, forked = step is not None and step.program, os.getpid() != _state.pid
    refused = _Refused(step, what, how)
    told = refused in _state.untold
    _state.untold.append(refused)
    if (program or forked) and not told:
        # What another process than the pad's says may stay with the step that started it.
        with contextlib.suppress(OSError):
            os.write(2, f"{message}\n".encode(errors="replace"))
        if _state.notes:
            with contextlib.suppress(OSError), open(_state.notes, "a", encoding="utf-8") as notes:
                notes.write(json.dumps([what, how]) + "\n")
    if program:
        raise ConnectionRefusedError(errno.ECONNREFUSED, message)
    if forked or trail.importing or get_ident() != _state.main_thread:
        raise SendRefusedAsError(errno.ECONNREFUSED, message)
    raise SendRefused(message)


def _by_library(trail: _Trail) -> str:
    named = [name for name in trail.libraries if name not in _CARRIERS]
    return f", sent by the {named[-1]} library" if named else ""


#: A bot's token in the path of its service's address, as Telegram's `/bot123:abc/getMe`.
_BOT_TOKEN = re.compile(r"(?<=/bot)\d+:[^/]+")


def _shown(url: str, step: _Step | None) -> str:
    """An address as a refusal says it: without its query and its login, and without a secret in its path."""
    url = re.sub(r"(?<=://)[^/@]*@", "", url.partition("?")[0])
    for name, secret in (_secrets(step) if step is not None else {}).items():
        url = url.replace(secret, f"[{name}]")
    return _BOT_TOKEN.sub("...", url)


# ── Requests ──────────────────────────────────────────────────────────────

_BODY_LIMIT = 5_000_000


def _body_text(body: object) -> str | None:
    """A request's body as text, unpacked; "" for none, and None when it isn't whole here, as a stream isn't."""
    if body is None:
        return ""
    if isinstance(body, Mapping):
        body = json.dumps(body, default=str)
    if isinstance(body, str):
        body = body.encode("utf-8", errors="replace")
    if not isinstance(body, (bytes, bytearray)) or len(body) > _BODY_LIMIT:
        return None
    raw = bytes(body)
    if raw[:2] == b"\x1f\x8b":
        import gzip
        import io

        with contextlib.suppress(OSError, EOFError), gzip.GzipFile(fileobj=io.BytesIO(raw)) as unpacked:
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
    return {host for address in addresses if (host := _host_of(address))}


def _verdict(method: object, url: str, *, body: object = None, headers: object = None) -> str:
    """What a request would send that nobody was asked about; "" for one that may go."""
    if not _guarded() or _request.get() == "":
        return ""
    name = (method.decode("latin-1") if isinstance(method, bytes) else str(method)).upper()
    text = _body_text(body)
    # A JSON object's fields, or a form's.
    fields: BodyFields | None = None if text is None else json_fields(text) or dict(parse_qsl(text)) or None
    if request_only_reads(name, url, body=fields, text=text, operation=_header(headers, "x-amz-target"),
                          model_provider=_host_of(url) in _model_hosts()):
        return ""
    if _request.get():
        return str(_request.get())  # The request of a call that was judged already.
    trail = _where()
    if trail.caller == "pad" or _is_a_client_of_the_check(trail) or _is_checked_read(trail) or _is_named(trail, method=name, url=url):
        return ""
    return f"{name} {_shown(url, trail.step)}{_by_library(trail)}"


def _note_redirect(method: str, url: str, *, status: int, location: str | None) -> None:
    """Remember where a server sends a request on to, a path of its own that
    no card can show: the library makes the same request there next."""
    step = _guarded()
    if step is None or not location or not 300 <= status < 400:
        return
    address = urljoin(url, location)
    if _host_of(address) == _host_of(url):
        step.sent_on.add((method.upper(), _plain_address(address)))


def _is_unseen() -> bool:
    """Whether the network is reached past Python's own sockets, where nothing here would see the request leave."""
    if "gevent" in sys.modules and sys.modules["socket"].socket.__module__.startswith("gevent"):
        return True
    asyncio = sys.modules.get("asyncio")
    loop = asyncio._get_running_loop() if asyncio is not None else None
    return loop is not None and not isinstance(loop, asyncio.BaseEventLoop)


@contextlib.contextmanager
def _under_way(verdict: str) -> Iterator[None]:
    """Send a request with its verdict, on which the sockets below act."""
    if verdict and _is_unseen():
        _refuse(verdict)
    token = _request.set(verdict)
    try:
        yield
    finally:
        _request.reset(token)


def _put(owner: Any, **guarded: Callable[..., Any]) -> None:
    """Put each guarded method in the place of the one it calls, under that
    one's name, by which a pool of processes sends it to its workers."""
    for name, method in guarded.items():
        functools.update_wrapper(method, getattr(owner, name))
        if isinstance(owner, ModuleType):
            method.__module__ = owner.__name__
        setattr(owner, name, method)


def _guard_http_client(module: ModuleType) -> None:
    connection = module.HTTPConnection
    request, putrequest, connect, send = connection.request, connection.putrequest, connection.connect, connection.send
    getresponse = connection.getresponse

    def address(self: Any, url: str) -> str:
        if "://" in url:
            return url
        scheme = "https" if isinstance(self, module.HTTPSConnection) else "http"
        tunnel = getattr(self, "_tunnel_host", None)
        host, port = (tunnel, self._tunnel_port) if tunnel else (self.host, self.port)
        return _address(scheme, host, port, url)

    def guarded_request(self, method, url, body=None, headers={}, **kwargs):  # noqa: B006 - http.client's own signature
        with _under_way(_verdict(method, address(self, url), body=body, headers=headers)):
            return request(self, method, url, body, headers, **kwargs)

    def guarded_putrequest(self, method, url, *args, **kwargs):
        # A request made whole was judged with its body. One made in pieces goes out later, when its headers end.
        self._anton_verdict = _verdict(method, address(self, url), body=...) if _request.get() is None else None
        self._anton_asked = str(method), address(self, url)
        return putrequest(self, method, url, *args, **kwargs)

    def guarded_getresponse(self, *args, **kwargs):
        response = getresponse(self, *args, **kwargs)
        asked = getattr(self, "_anton_asked", None)
        if asked is not None:
            _note_redirect(*asked, status=response.status, location=_header(response.headers, "location"))
        return response

    def guarded_connect(self):
        with _in_its_request(self):
            return connect(self)

    def guarded_send(self, data):
        with _in_its_request(self):
            return send(self, data)

    _put(connection, request=guarded_request, putrequest=guarded_putrequest, connect=guarded_connect, send=guarded_send,
         getresponse=guarded_getresponse)


def _in_its_request(connection: Any) -> contextlib.AbstractContextManager[None]:
    verdict = getattr(connection, "_anton_verdict", None)
    return contextlib.nullcontext() if verdict is None or _request.get() is not None else _under_way(verdict)


def _address(scheme: str, host: str, port: int | None, path: str) -> str:
    """A request's whole address, with a port its scheme doesn't imply."""
    named = f"[{host}]" if ":" in host else host
    return f"{scheme}://{named}{'' if port in (None, {'https': 443, 'http': 80}.get(scheme)) else f':{port}'}{path}"


def _guard_urllib3(module: ModuleType) -> None:
    pool = module.HTTPConnectionPool
    urlopen = pool.urlopen

    def guarded(self, method, url, body=None, headers=None, *args, **kwargs):
        address = url if "://" in url else _address(self.scheme, self.host.strip("[]"), self.port, url)
        with _under_way(_verdict(method, address, body=body, headers=headers)):
            return urlopen(self, method, url, body, headers, *args, **kwargs)

    _put(pool, urlopen=guarded)


def _guard_httpcore(module: ModuleType) -> None:
    handle, handle_async = module.ConnectionPool.handle_request, module.AsyncConnectionPool.handle_async_request

    def address(request: Any) -> str:
        url = request.url
        return _address(url.scheme.decode(), url.host.decode(), url.port, url.target.decode())

    def verdict(request: Any) -> str:
        # A body sent in pieces is left alone, since reading it here would use it up.
        held = (getattr(request.stream, name, None) for name in ("_stream", "_content"))
        body = next((b for b in held if isinstance(b, bytes)), request.stream)
        return _verdict(request.method, address(request), body=body, headers=request.headers)

    def noted(request: Any, response: Any) -> Any:
        _note_redirect(request.method.decode("latin-1"), address(request), status=response.status,
                       location=_header(response.headers, "location"))
        return response

    def guarded(self, request):
        with _under_way(verdict(request)):
            return noted(request, handle(self, request))

    async def guarded_async(self, request):
        with _under_way(verdict(request)):
            return noted(request, await handle_async(self, request))

    _put(module.ConnectionPool, handle_request=guarded)
    _put(module.AsyncConnectionPool, handle_async_request=guarded_async)


def _guard_aiohttp(module: ModuleType) -> None:
    session = module.ClientSession
    request = session._request

    async def judged(self, trail, method, str_or_url, kwargs):
        url = str(self._build_url(str_or_url)) if hasattr(self, "_build_url") else str(str_or_url)
        body = kwargs.get("json") if kwargs.get("json") is not None else kwargs.get("data")
        # In the task's own context alone: the thread runs other requests before this one ends.
        token = _task_trail.set(trail)
        try:
            with _under_way(_verdict(method, url, body=body, headers=kwargs.get("headers"))):
                return await request(self, method, str_or_url, **kwargs)
        finally:
            _task_trail.reset(token)

    def guarded(self, method, str_or_url, **kwargs):
        # Called on the step's line, and run wherever the step awaits it.
        return judged(self, _where(), method, str_or_url, kwargs)

    _put(session, _request=guarded)


def _guard_botocore(module: ModuleType) -> None:
    client = module.BaseClient
    call = client._make_api_call

    def guarded(self, operation_name, api_params):
        # The operation's name says more than its request, whose method is often POST for a read.
        verdict, address = "", str(self.meta.endpoint_url)
        if _guarded() and not is_this_computer(_host_of(address)) and not aws_operation_reads(
                operation_name, statement=aws_statement(api_params)):
            trail = _where()
            if trail.caller != "pad" and not _is_checked_read(trail) and not _is_named(trail, operation=operation_name):
                verdict = f"{operation_name} to {address}{_by_library(trail)}"
        with _under_way(verdict):
            return call(self, operation_name, api_params)

    _put(client, _make_api_call=guarded)


# ── Connections and what is said on them ──────────────────────────────────

@dataclass
class _Talk:
    """What is known of one connection."""

    #: The host of a connection that became a WebSocket.
    web_socket: str = ""
    #: A library that is judged by its requests uses it, so what else it says there keeps those going.
    carries_requests: bool = False
    #: Another computer opened it, so what this one says is an answer.
    incoming: bool = False
    #: The step whose card named what it says there.
    allowed: _Step | None = None


@dataclass(frozen=True)
class _Peer:
    host: str
    port: int | None = None
    tls: bool = False
    at: tuple[Any, ...] = ()

    def __str__(self) -> str:
        return self.host if self.port is None else f"{self.host}:{self.port}"


_talks: weakref.WeakKeyDictionary[Any, _Talk] = weakref.WeakKeyDictionary()
_HTTP_START = re.compile(rb"([A-Z]+) (\S+) HTTP/1\.[01]\r\n")
_UPGRADES = re.compile(rb"\r\nupgrade: *websocket\r\n", re.I)
_SAID_HOST = re.compile(rb"\r\nhost:([^\r\n]*)\r\n", re.I)
#: Where a name is looked up, by TCP too when the answer is long.
_NAMES_PORT = 53
#: Name lookups, on this network too, and the time: all a UDP message asks there is a read.
_ASKING_PORTS = frozenset({_NAMES_PORT, 123, 5353})
#: The frames that keep a WebSocket open or end it: close, ping and pong.
_WEB_SOCKET_CONTROL = frozenset({8, 9, 10})


def _own_address(end: Any) -> str:
    return str(end.getsockname()[0])


def _peer_of(end: Any, address: object = None) -> _Peer | None:
    """Who a connection leads to; None where nothing said on it leaves this computer."""
    if hasattr(end, "getpeername"):
        socket, named = sys.modules["socket"], address
        server_side, server_name = getattr(end, "server_side", None), getattr(end, "server_hostname", None)
        tls = server_side is not None
        if end.family not in (socket.AF_INET, socket.AF_INET6) or end.type not in (socket.SOCK_STREAM, socket.SOCK_DGRAM):
            return None
        try:
            named = named or end.getpeername()
            if end.type == socket.SOCK_STREAM and _own_address(end) == named[0]:
                return None  # Another address of this same computer.
        except OSError:
            return None
        if end.type == socket.SOCK_DGRAM and (end.proto not in (0, socket.IPPROTO_UDP) or named[1] in _ASKING_PORTS):
            return None
        if named[1] == _NAMES_PORT:
            return None
    elif hasattr(end, "get_extra_info"):  # An event loop's own TLS.
        named, tls = end.get_extra_info("peername"), True
        server_side, server_name = (getattr(end._ssl_protocol, name, None) for name in ("_server_side", "_server_hostname"))
    else:  # TLS apart from any socket.
        server_side, server_name, tls = end.server_side, end.server_hostname, True
        named = (server_name or "a server", None)
    if server_side or not isinstance(named, tuple) or is_this_computer(str(named[0])) or is_this_computer(str(server_name)):
        return None
    return _Peer(server_name or _state.hosts.get(str(named[0]), str(named[0])), named[1], tls, at=named[:2])


def _judge_message(end: Any, data: Any, *, address: object = None) -> None:
    """Refuse what is about to be said on a connection, where the guard is on
    and nothing says that it may. `end` is the socket, or what holds its TLS."""
    step = _guarded()
    if step is None:
        return
    talk = _talks.setdefault(end, _Talk())
    if talk.incoming:
        return
    with contextlib.suppress(TypeError, ValueError):
        data = memoryview(data).cast("B")
    verdict, start = _request.get(), bytes(data[:65_536])
    asked = _HTTP_START.match(start)
    if asked is not None and _UPGRADES.search(start):
        talk.web_socket = _said_host(start) or "a server"
    if verdict == "":
        talk.carries_requests = True
        return
    if verdict and _is_of_the_network(end):
        _refuse(verdict)  # Even to this computer, which may only hand the request on.
    if not start or talk.allowed is step:
        return
    peer = _peer_of(end, address)
    if peer is None or peer.at in step.opened:
        return
    if not peer.tls and start[0] in range(0x14, 0x18) and start[1:2] == b"\x03":
        return  # TLS, whose own messages are judged where they are written.
    if asked is not None:
        _judge_written_request(peer, asked, start)
        talk.carries_requests = True
        return
    if talk.web_socket:
        if start[0] & 0x0F in _WEB_SOCKET_CONTROL:
            return
        what = f"a WebSocket message to {talk.web_socket}"
    elif talk.carries_requests:
        return
    else:
        what = f"a message to {peer}"
    trail = _where()
    if trail.caller == "pad" or _is_checked_read(trail):
        return
    if not talk.web_socket and (_is_a_client_of_the_check(trail) or "smtplib" in trail.libraries):
        return  # An email is judged where its first command leaves (`_guard_mail`).
    if not _is_named(trail, message=not talk.web_socket):
        _refuse(f"{what}{_by_library(trail)}", _HOW_MESSAGE)
    talk.allowed = step


def _said_host(head: bytes) -> str:
    said = _SAID_HOST.search(head)
    return said.group(1).decode("latin-1").strip() if said else ""


def _is_of_the_network(end: Any) -> bool:
    socket = sys.modules["socket"]
    return getattr(end, "family", socket.AF_INET) in (socket.AF_INET, socket.AF_INET6)


def _judge_written_request(peer: _Peer, asked: re.Match[bytes], start: bytes) -> None:
    """Judge a request that code wrote out on a connection itself."""
    method, target = (part.decode("latin-1") for part in asked.groups())
    if method == "CONNECT":
        return  # What goes through the tunnel is judged there.
    head, _, body = start.partition(b"\r\n\r\n")
    host = _said_host(head + b"\r\n") or str(peer)
    url = target if "://" in target else f"{'https' if peer.tls else 'http'}://{host}{target}"
    headers = [tuple(line.split(b": ", 1)) for line in head.split(b"\r\n")[1:]]
    length = _header(headers, "content-length") or "0"
    whole = length.isdigit() and len(body) >= int(length) and _header(headers, "transfer-encoding") is None
    verdict = _verdict(method, url, body=body if whole else ..., headers=headers)
    if verdict:
        _refuse(verdict)


def _reach(end: Any = None, address: object = None) -> None:
    """Refuse a request that may not go as it looks up its host or connects,
    and note a connection that the card named."""
    verdict = _request.get()
    if verdict and _is_of_the_network(end):
        _refuse(verdict)
    step = _guarded()
    if step is not None and isinstance(address, tuple) and any(s.route == "socket" for s in step.guard.sends) and _opens(_where()):
        step.opened.add(address[:2])


def _is_called_by(names: frozenset[str], *files: str) -> bool:
    """Whether the guarded method's caller is one of an event loop's own, which judged the message as the step wrote it."""
    code = sys._getframe(2).f_code
    return code.co_name in names and code.co_filename.endswith(files)


_LOOP_WRITES = frozenset({
    "write", "writelines", "_write_ready", "_write_send", "_write_sendmsg", "_sendto_ready", "_write_to_self",
})
_LOOP_FILES = ("selector_events.py", "proactor_events.py")
_LOOP_TLS_WRITES = frozenset({"_do_write", "_process_write_backlog", "feed_appdata"})


def _guard_sockets(module: ModuleType) -> None:
    plain = module.socket
    connect, connect_ex, accept, lookup = plain.connect, plain.connect_ex, plain.accept, module.getaddrinfo
    send, sendall, sendto = plain.send, plain.sendall, plain.sendto

    def guarded_connect(self, address):
        _reach(self, address)
        return connect(self, address)

    def guarded_connect_ex(self, address):
        _reach(self, address)
        return connect_ex(self, address)

    def guarded_lookup(host, *args, **kwargs):
        _reach()
        found = lookup(host, *args, **kwargs)
        if isinstance(host, str) and _guarded() is not None:
            _state.hosts.update({str(at[0]): host for *_, at in found if at[0] != host})
        return found

    def guarded_accept(self):
        taken, address = accept(self)
        _talks[taken] = _Talk(incoming=True)
        return taken, address

    def guarded_send(self, data, *args):
        if not _is_called_by(_LOOP_WRITES, *_LOOP_FILES):
            _judge_message(self, data)
        return send(self, data, *args)

    def guarded_sendall(self, data, *args):
        _judge_message(self, data)
        return sendall(self, data, *args)

    def guarded_sendto(self, data, *args):
        if not _is_called_by(_LOOP_WRITES, *_LOOP_FILES):
            _judge_message(self, data, address=args[-1] if args else None)
        return sendto(self, data, *args)

    _put(module, getaddrinfo=guarded_lookup)
    _put(plain, connect=guarded_connect, connect_ex=guarded_connect_ex, accept=guarded_accept,
         send=guarded_send, sendall=guarded_sendall, sendto=guarded_sendto)
    if hasattr(plain, "sendmsg"):
        sendmsg = plain.sendmsg

        def guarded_sendmsg(self, buffers, ancdata=(), flags=0, address=None):
            buffers = list(buffers)
            if buffers and not _is_called_by(_LOOP_WRITES, *_LOOP_FILES):
                _judge_message(self, buffers[0], address=address)
            return sendmsg(self, buffers, ancdata, flags, address)

        _put(plain, sendmsg=guarded_sendmsg)


def _guard_tls(module: ModuleType) -> None:
    for kind, names in ((module.SSLSocket, ("send", "write")), (module.SSLObject, ("write",))):
        for name in names:
            _put(kind, **{name: _judged_write(getattr(kind, name))})


@dataclass(eq=False)
class _OpenSslEnd:
    """A connection of pyOpenSSL, which Twisted uses, as `_peer_of` reads Python's own TLS."""

    server_hostname: str | None
    server_side: bool = False


def _guard_openssl(module: ModuleType) -> None:
    connection = module.Connection
    accept = connection.set_accept_state

    def guarded_accept(self):
        self._anton_end = _OpenSslEnd(None, server_side=True)
        return accept(self)

    def judged(write: Callable[..., Any]) -> Callable[..., Any]:
        def guarded(self, buf, *args, **kwargs):
            if "_anton_end" not in self.__dict__:
                self._anton_end = _OpenSslEnd((self.get_servername() or b"").decode("latin-1") or None)
            _judge_message(self._anton_end, buf)
            return write(self, buf, *args, **kwargs)

        return guarded

    _put(connection, set_accept_state=guarded_accept, send=judged(connection.send), sendall=judged(connection.sendall))


def _judged_write(write: Callable[..., Any]) -> Callable[..., Any]:
    def guarded(self, data, *args):
        if not _is_called_by(_LOOP_TLS_WRITES, "sslproto.py"):
            _judge_message(self, data)
        return write(self, data, *args)

    return guarded


def _guard_connections(module: ModuleType) -> None:
    """A connection of `multiprocessing` writes past the socket's methods, so it is judged as it opens."""
    client = module.SocketClient

    def guarded(address):
        connection = client(address)
        end = sys.modules["socket"].socket(fileno=connection.fileno())
        try:
            _judge_message(end, b"message")
        finally:
            end.detach()
        return connection

    _put(module, SocketClient=guarded)


def _guard_mail(module: ModuleType) -> None:
    mail = module.SMTP.mail

    def guarded(self, *args, **kwargs):
        # The first command of every message, whichever method sends it.
        host = str(getattr(self, "_host", "") or "a mail server")
        if _guarded() and not is_this_computer(host):
            trail = _where()
            if trail.caller != "pad" and not _is_named(trail):
                _refuse(f"an email through {host}{_by_library(replace(trail, libraries=trail.libraries[1:]))}", _HOW_EMAIL)
        return mail(self, *args, **kwargs)

    _put(module.SMTP, mail=guarded)


# ── Tasks and threads ─────────────────────────────────────────────────────

def _guard_loop(module: ModuleType) -> None:
    """A task and a call from another thread run in a copy of the context they are made in, so that carries the trail."""
    loop = module.BaseEventLoop
    create_task, call_soon, lookup = loop.create_task, loop.call_soon_threadsafe, loop.getaddrinfo

    def guarded_task(self, coro, **kwargs):
        if not _tells_apart():
            return create_task(self, coro, **kwargs)
        trail = _with_origin(_where(), coro)
        if kwargs.get("context") is not None:
            with contextlib.suppress(RuntimeError):  # The context is in use, so it holds a trail.
                kwargs["context"].run(_task_trail.set, trail)
        token = _task_trail.set(trail)
        try:
            return create_task(self, coro, **kwargs)
        finally:
            _task_trail.reset(token)

    def guarded_call(self, callback, *args, **kwargs):
        if not _tells_apart():
            return call_soon(self, callback, *args, **kwargs)
        token = _task_trail.set(_where())
        try:
            return call_soon(self, callback, *args, **kwargs)
        finally:
            _task_trail.reset(token)

    async def guarded_lookup(self, *args, **kwargs):
        _reach()
        return await lookup(self, *args, **kwargs)

    _put(loop, create_task=guarded_task, call_soon_threadsafe=guarded_call, getaddrinfo=guarded_lookup)


def _tells_apart() -> bool:
    """Whether it matters what made a task. It doesn't in a program that may only read, whose tasks are all its own."""
    step = _state.step
    return step is not None and not (step.program and not step.tool and step.guard is not None and not step.guard.sends)


def _with_origin(trail: _Trail, coro: object) -> _Trail:
    """The trail with the line that made a coroutine, which may not be the line that runs it."""
    made = getattr(coro, "cr_origin", None) or ()
    if not made or made[0][0] != CELL_FILENAME or trail.step is None:
        return trail
    _, line, function = made[0]
    ours = any(code.co_name == function and code.co_firstlineno <= line for code in trail.step.codes.values())
    return replace(trail, lines=trail.lines | {line}) if ours else trail


def _guard_loop_writes(module: ModuleType) -> None:
    """An event loop takes an error of its socket for a lost connection, so its writes are judged before it has them."""
    stream, datagram = module._SelectorSocketTransport, module._SelectorDatagramTransport
    write, writelines, sendto = stream.write, stream.writelines, datagram.sendto

    def guarded_write(self, data):
        _judge_message(self._sock, data)
        return write(self, data)

    def guarded_lines(self, list_of_data):
        list_of_data = list(list_of_data)
        if list_of_data:
            _judge_message(self._sock, list_of_data[0])
        return writelines(self, list_of_data)

    def guarded_sendto(self, data, addr=None):
        _judge_message(self._sock, data, address=addr)
        return sendto(self, data, addr)

    _put(stream, write=guarded_write, writelines=guarded_lines)
    _put(datagram, sendto=guarded_sendto)


def _guard_loop_tls(module: ModuleType) -> None:
    transport = module._SSLProtocolTransport
    write = transport.write

    def guarded(self, data):
        _judge_message(self, data)
        return write(self, data)

    _put(transport, write=guarded)


def _guard_windows_loop(module: ModuleType) -> None:
    """asyncio on Windows connects and sends through the system's own calls, past the socket's methods."""
    proactor = module.IocpProactor
    connect, accept, send, sendto = proactor.connect, proactor.accept, proactor.send, proactor.sendto

    def guarded_connect(self, conn, address):
        _reach(conn, address)
        return connect(self, conn, address)

    def guarded_accept(self, listener):
        taken = accept(self, listener)
        taken.add_done_callback(note_accepted)
        return taken

    def note_accepted(taken):
        if not taken.cancelled() and taken.exception() is None:
            _talks[taken.result()[0]] = _Talk(incoming=True)

    def guarded_send(self, conn, buf, flags=0):
        if hasattr(conn, "family"):
            _judge_message(conn, buf)
        return send(self, conn, buf, flags)

    def guarded_sendto(self, conn, buf, flags=0, addr=None):
        _judge_message(conn, buf, address=addr)
        return sendto(self, conn, buf, flags, addr)

    _put(proactor, connect=guarded_connect, accept=guarded_accept, send=guarded_send, sendto=guarded_sendto)


def _guard_threads(module: ModuleType) -> None:
    thread = module.Thread
    init, start, bootstrap = thread.__init__, thread.start, thread._bootstrap_inner

    def guarded_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self._anton_trail = _where()

    def guarded_start(self):
        made, now = getattr(self, "_anton_trail", None), _where()
        # A thread is often made on one line, which names what it runs, and started on another.
        self._anton_trail = replace(now, lines=now.lines | made.lines) if made is not None and made.step is now.step else now
        return start(self)

    def guarded_bootstrap(self):
        _thread.trail = self.__dict__.pop("_anton_trail", None)
        return bootstrap(self)

    _put(thread, __init__=guarded_init, start=guarded_start, _bootstrap_inner=guarded_bootstrap)


def _guard_pools(module: ModuleType) -> None:
    pool = module.ThreadPoolExecutor
    submit = pool.submit

    def guarded(self, fn, /, *args, **kwargs):
        # The pool may be an earlier step's, so what it runs belongs to the step that hands it over.
        return submit(self, _run_carried, _where(), fn, *args, **kwargs)

    _put(pool, submit=guarded)


def _guard_worker_pools(module: ModuleType) -> None:
    """The same for `multiprocessing`'s pool of threads. A pool of processes hands its work to other programs."""
    pool = module.ThreadPool

    def carried(hand_over: Callable[..., Any]) -> Callable[..., Any]:
        def guarded(self, func, *args, **kwargs):
            return hand_over(self, functools.partial(_run_carried, _where(), func), *args, **kwargs)

        return guarded

    for name in ("apply_async", "_map_async", "imap", "imap_unordered"):
        _put(pool, **{name: carried(getattr(pool, name))})


def _run_carried(trail: _Trail, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Run a worker's job as part of the step that handed it over, not of the one that started the worker."""
    token, before = _task_trail.set(trail), getattr(_thread, "trail", None)
    _thread.trail = trail
    try:
        return fn(*args, **kwargs)
    finally:
        _task_trail.reset(token)
        _thread.trail = before


# ── Programs ──────────────────────────────────────────────────────────────

#: Put first on the import path of each program a step starts, so a Python there loads this guard before its own code.
_CHILD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "child_guard")
_NOTES_NAME = "ANTON_SEND_GUARD_NOTES"
#: What a program may do, as a `CellGuard`: a process of a pool what its step may, and any other what the card or the
#: check read on the lines that start it.
_GUARD_NAME = "ANTON_SEND_GUARD_ALLOWS"
#: The programs, by name, whose commands the check cleared where this one was started.
_CLEARED_NAME = "ANTON_SEND_GUARD_CLEARED"
_FILE_LIMIT = 1_000_000
_SECRET_FIELD = re.compile(r"PASS|PWD|SECRET|TOKEN|KEY|CREDENTIAL|AUTH|DSN|CONN\w*STR|COOKIE|PRIVATE")
#: Shorter values are hosts, ports and names that other text holds by chance.
_SECRET_LENGTH = 8
_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh"})


def _program_env(
    env: Mapping[Any, Any], step: _Step, *, handed: Iterable[str] = (), sends: tuple[NamedSend, ...] = (),
    reads: tuple[ReadCall, ...] = (), cleared: Iterable[str] = (),
) -> dict[Any, Any]:
    """What a program the card didn't name starts with: `env` without the
    saved credentials, but for those `handed`, under whatever name it holds
    them, and with the folder that starts this guard in a Python, which lets
    out `sends`, `reads` and what an installed tool among `cleared` sends."""
    secrets = _secrets(step, but=handed)
    kept = {}
    for name, value in env.items():
        said, text = os.fsdecode(name), os.fsdecode(value) if isinstance(value, (str, bytes)) else ""
        if said in (_GUARD_NAME, _CLEARED_NAME) or said in step.withheld and said not in handed or any(s in text for s in secrets.values()):
            continue
        kept[name] = value
    path = next((name for name in kept if os.fsdecode(name) == "PYTHONPATH"), "PYTHONPATH")
    kept[path] = _with_folder(kept.get(path))
    if _state.notes:
        kept[_NOTES_NAME] = _state.notes
    if sends or reads:
        kept[_GUARD_NAME] = CellGuard(sends=sends, reads=reads).to_json()
    if cleared:
        kept[_CLEARED_NAME] = os.pathsep.join(cleared)
    return kept


def _worker_env(env: Mapping[Any, Any], step: _Step, *, handed: Iterable[str] | None = None) -> dict[Any, Any]:
    """What a process of a pool starts with, which does the step's own work: it may send what the step may."""
    sends, reads = (step.guard.sends, step.guard.reads) if step.guard is not None else ((), ())
    if handed is None:
        handed = step.withheld if sends else ()
    return _program_env(env, step, handed=handed, sends=sends, reads=reads)


def _with_folder(path: object) -> str:
    rest = os.fsdecode(path) if isinstance(path, (str, bytes)) else ""
    parts = [part for part in rest.split(os.pathsep) if part and part != _CHILD_FOLDER] if rest else []
    return os.pathsep.join([_CHILD_FOLDER, *parts])


def _secrets(step: _Step, *, but: Iterable[str] = ()) -> dict[str, str]:
    """The withheld credentials whose value says a secret, and not a host or a name it is the same as."""
    secret = {name for name, value in step.withheld.items()
              if len(value) >= _SECRET_LENGTH and _SECRET_FIELD.search(name.rpartition("__")[2])}
    plain = {value for name, value in step.withheld.items() if name not in secret}
    return {name: step.withheld[name] for name in sorted(secret) if name not in but and step.withheld[name] not in plain}


def _names_of(program: str) -> set[str]:
    base = re.split(r"[\\/]", program)[-1]
    base = re.sub(r"(?i)\.exe\Z", "", base)
    return {base, "python"} if re.fullmatch(r"python[\d.]*", base) else {base}


@dataclass(frozen=True)
class _Start:
    """How one program starts: its environment, and the credentials it may be told."""

    env: Mapping[Any, Any]
    handed: frozenset[str] | None = None


def _installed_tool(cleared: Iterable[str]) -> str:
    """The script this program runs, where it is one of `cleared` and a
    package put it beside its Python, as `dbt` is; "" for any other. What a
    tool does is its command, which the check read. A script of the project's
    own is code, which this guard still judges."""
    script = os.path.abspath(sys.argv[0])
    if not any(_names_of(script) & _names_of(program) for program in cleared):
        return ""
    import site

    folders = [os.path.dirname(sys.executable), *(
        os.path.join(base, "Scripts" if os.name == "nt" else "bin") for base in (sys.prefix, site.getuserbase()))]
    folder = os.path.dirname(os.path.realpath(script))
    return script if any(os.path.realpath(one) == folder for one in folders) else ""


def _judge_start(command: str | Sequence[object], *, env: Mapping[Any, Any] | None, cwd: object = None) -> _Start | None:
    """Refuse a program that would send something nobody was asked about, and
    say how any other starts. None leaves the start as the caller has it."""
    if _starting.get() or _state.step is None:
        return None
    trail = _where()
    step = trail.step
    given = os.environ if env is None else env
    if step is None or not step.on:
        return _Start(dict(given))
    assert step.guard is not None
    said = os.fsdecode(command) if isinstance(command, (str, bytes)) else [
        os.fsdecode(word) if isinstance(word, (bytes, str, os.PathLike)) else str(word) for word in command]
    named = tuple(send for send in step.guard.sends if trail.is_at(send))
    if any(send.route in ("program", "script") for send in named):
        return _Start(dict(given))
    reads = tuple(read for read in step.guard.reads if trail.is_at(read))
    if named:  # The card named what the program sends, as it does for Python code in a command.
        return _Start(_program_env(given, step, handed=step.withheld, sends=named, reads=reads))
    words = said.split() if isinstance(said, str) else said
    names = _names_of(words[0]) if words else set()
    if isinstance(said, str):  # A shell's line, which starts the shell and each program in it.
        names = {name for word in words for name in _names_of(word)} | {"sh", "bash", "cmd"}
    cleared = [at for at in step.guard.launches
               if names & {name for program in at.programs for name in _names_of(program)}
               and trail.is_at(at)]
    handed = frozenset(name for at in cleared for name in at.credentials)
    if not cleared:
        _refuse_command(said, env=given, cwd=cwd)
    _refuse_secret(step, said if isinstance(said, str) else "\n".join(said), program=words[0] if words else "", but=handed)
    step.started_without = step.started_without or any(name not in handed for name in step.withheld)
    programs = dict.fromkeys(program for at in cleared for program in at.programs)
    return _Start(_program_env(given, step, handed=handed, reads=reads, cleared=programs), handed)


def _refuse_command(command: str | Sequence[str], *, env: Mapping[Any, Any], cwd: object) -> None:
    try:
        sent = launch_sends(command, env={os.fsdecode(k): os.fsdecode(v) for k, v in env.items()},
                            read_file=functools.partial(_file_text, cwd))
    except ValueError:
        sent = "a command whose words can't be read"
    if sent:
        _refuse(sent, _HOW_COMMAND)


def _refuse_secret(step: _Step, text: str, *, program: str, but: Iterable[str]) -> None:
    held = [name for name, secret in _secrets(step, but=but).items() if secret in text]
    if held:
        _refuse(f"the saved credential {held[0]} to the program {min(_names_of(program), key=len)}", _HOW_CREDENTIAL)


def _file_text(cwd: object, name: str) -> str | None:
    path = os.path.join(os.fsdecode(cwd) if isinstance(cwd, (str, bytes, os.PathLike)) else os.getcwd(), name)
    if not os.path.isfile(path):
        return None
    with contextlib.suppress(OSError), open(path, encoding="utf-8", errors="replace") as file:
        text = file.read(_FILE_LIMIT + 1)
        return text if len(text) <= _FILE_LIMIT else None
    return None


_POPEN_ARGUMENTS = ("args", "bufsize", "executable", "stdin", "stdout", "stderr", "preexec_fn", "close_fds", "shell", "cwd", "env")


def _guard_subprocess(module: ModuleType) -> None:
    popen = module.Popen
    init, communicate = popen.__init__, popen.communicate

    def guarded(self, *args, **kwargs):
        given = {**dict(zip(_POPEN_ARGUMENTS, args)), **kwargs}
        command = given.get("args", ())
        if isinstance(command, os.PathLike):
            command = [command]
        if isinstance(command, (str, bytes)) and not given.get("shell") and os.name != "nt":
            command = [command]
        elif given.get("shell") and not isinstance(command, (str, bytes)):
            command = next(iter(command), "")
        if given.get("executable") and not given.get("shell") and not isinstance(command, (str, bytes)):
            command = [given["executable"], *list(command)[1:]]
        start = _judge_start(command, env=given.get("env"), cwd=given.get("cwd"))
        if start is None:
            return init(self, *args, **kwargs)
        self._anton_handed = start.handed
        rest = args[len(_POPEN_ARGUMENTS):]
        token = _starting.set(True)
        try:
            if rest:
                return init(self, *(given[name] if name != "env" else start.env for name in _POPEN_ARGUMENTS), *rest, **kwargs)
            return init(self, **{**given, "env": start.env})
        finally:
            _starting.reset(token)

    def guarded_communicate(self, input=None, timeout=None):  # noqa: A002 - subprocess's own signature
        step, handed = _where().step, getattr(self, "_anton_handed", None)
        if isinstance(input, (str, bytes)) and step is not None and handed is not None:
            words = self.args if isinstance(self.args, (list, tuple)) else [self.args]
            program, text = os.fsdecode(words[0]).partition(" ")[0], os.fsdecode(input)
            if _names_of(program) & _SHELLS:
                _refuse_command(text, env=os.environ, cwd=None)
            _refuse_secret(step, text, program=program, but=handed)
        return communicate(self, input, timeout)

    _put(popen, __init__=guarded, communicate=guarded_communicate)


#: The system's own ways to start a program, with their arguments. The ones that take no environment read the process's own.
_STARTS_A_PROGRAM = {
    "system": ("command",), "execv": ("path", "argv"), "execve": ("path", "argv", "env"),
    "posix_spawn": ("path", "argv", "env"), "posix_spawnp": ("path", "argv", "env"),
    "spawnv": ("mode", "file", "args"), "spawnve": ("mode", "file", "args", "env"),
    "spawnvp": ("mode", "file", "args"), "spawnvpe": ("mode", "file", "args", "env"),
}


def _guard_system() -> None:
    for name in _STARTS_A_PROGRAM:
        if hasattr(os, name):
            _put(os, **{name: _guarded_start(name, getattr(os, name))})


def _guarded_start(name: str, start_program: Callable[..., Any]) -> Callable[..., Any]:
    takes = _STARTS_A_PROGRAM[name]
    env_at = takes.index("env") if "env" in takes else None

    def guarded(*args, **kwargs):
        args = (*args, *(kwargs.pop(one) for one in takes[len(args):] if one in kwargs))
        if len(args) < len(takes):
            return start_program(*args, **kwargs)  # Python says what is missing.
        words = args[1:] if name.startswith("spawn") else args
        start = _judge_start(args[0] if name == "system" else [words[0], *list(words[1])[1:]],
                             env=None if env_at is None else args[env_at])
        if start is None:
            return start_program(*args, **kwargs)
        token = _starting.set(True)
        try:
            if env_at is not None:
                return start_program(*args[:env_at], start.env, *args[env_at + 1:], **kwargs)
            with _process_env(start.env):
                return start_program(*args, **kwargs)
        finally:
            _starting.reset(token)

    return guarded


def _guard_workers(module: ModuleType) -> None:
    """A process of `multiprocessing` runs the step's own functions under this guard, so it reads the saved credentials as they do."""
    process = module.BaseProcess
    start = process.start

    def guarded(self):
        step = _guarded()
        if step is None:
            return start(self)
        with _process_env(_worker_env(os.environ, step, handed=step.withheld)):
            return start(self)

    _put(process, start=guarded)


def _pool_env(env: Mapping[Any, Any], step: _Step) -> dict[Any, Any]:
    """The environment of a pool's process that starts from a copy of
    `os.environ`, which holds the step's own values and not the guard's."""
    return _worker_env(env, step, handed=None if step.program and not step.tool else step.withheld)


def _guard_windows_workers(module: ModuleType) -> None:
    """In a virtual environment, Windows starts a pool's process from such a copy, and `loky` always does."""
    windows = module._winapi
    create = windows.CreateProcess

    def guarded(program, command, process, thread, inherit, flags, env, *rest):
        step = _guarded()
        if step is not None and env is not None:
            env = _pool_env(env, step)
        return create(program, command, process, thread, inherit, flags, env, *rest)

    module._winapi = SimpleNamespace(**{**vars(windows), "CreateProcess": guarded})


def _guard_loky_workers(module: ModuleType) -> None:
    """The pool of `joblib`, which runs its processes past the ways to start a program guarded above."""
    fork_exec = module.fork_exec

    def guarded(cmd, keep_fds, env=None):
        step = _guarded()
        if step is not None:
            env = _pool_env({**os.environ, **(env or {})}, step)
        return fork_exec(cmd, keep_fds, env=env)

    _put(module, fork_exec=guarded)


def _guard_terminal(module: ModuleType) -> None:
    spawn = module.spawn

    def guarded(argv, *args, **kwargs):
        words = [argv] if isinstance(argv, str) else list(argv)
        start = _judge_start(words, env=None)
        if start is None:
            return spawn(argv, *args, **kwargs)
        token = _starting.set(True)
        try:
            with _process_env(start.env):
                return spawn(argv, *args, **kwargs)
        finally:
            _starting.reset(token)

    _put(module, spawn=guarded)


_putenv, _unsetenv = os.putenv, os.unsetenv


@contextlib.contextmanager
def _process_env(wanted: Mapping[Any, Any]) -> Iterator[None]:
    """Hold `wanted` in the process's own environment while a program starts that reads it there."""
    _settle(wanted)
    try:
        yield
    finally:
        _settle()


def _settle(wanted: Mapping[Any, Any] | None = None) -> None:
    """Make the process's own environment, which a program started any other
    way than `subprocess` reads, hold what such a program may be given.
    `os.environ` keeps every value: the cell's own Python reads them there."""
    step = _state.step
    if wanted is None:
        wanted = _worker_env(os.environ, step) if step is not None and step.on else dict(os.environ)
    changed = {name for name in (*wanted, *os.environ) if wanted.get(name) != os.environ.get(name)}
    for name in changed | _state.changed:
        value = wanted.get(name)
        if value is None:
            _unsetenv(name)
        else:
            _putenv(name, value)
    _state.changed = frozenset(changed)


def _guard_environment() -> None:
    """Keep that true when the cell sets a variable: `os.environ` calls these two."""
    def guarded_putenv(name, value):
        step = _state.step
        if step is None or not step.on:
            return _putenv(name, value)
        kept = _worker_env({name: value}, step)
        if name in kept:
            _putenv(name, os.fsencode(kept[name]) if isinstance(name, bytes) else kept[name])
        else:
            _unsetenv(name)
        if value != kept.get(name):
            _state.changed |= {os.fsdecode(name)}

    def guarded_unsetenv(name):
        step = _state.step
        if os.fsdecode(name) == "PYTHONPATH" and step is not None and step.on:
            return _putenv(name, os.fsencode(_CHILD_FOLDER) if isinstance(name, bytes) else _CHILD_FOLDER)
        return _unsetenv(name)

    _put(os, putenv=guarded_putenv, unsetenv=guarded_unsetenv)


# ── Putting the guard in place ────────────────────────────────────────────

#: Modules to guard, each as it loads: those a cell may import after the guard starts, and Python's own, which a
#: program that never sends anything doesn't load.
_GUARDED: dict[str, Callable[[ModuleType], None]] = {
    "socket": _guard_sockets,
    "ssl": _guard_tls,
    "smtplib": _guard_mail,
    "multiprocessing.connection": _guard_connections,
    "multiprocessing.popen_spawn_win32": _guard_windows_workers,
    "loky.backend.popen_loky_win32": _guard_windows_workers,
    "loky.backend.fork_exec": _guard_loky_workers,
    "joblib.externals.loky.backend.popen_loky_win32": _guard_windows_workers,
    "joblib.externals.loky.backend.fork_exec": _guard_loky_workers,
    "http.client": _guard_http_client,
    "subprocess": _guard_subprocess,
    "pty": _guard_terminal,
    "asyncio.base_events": _guard_loop,
    "asyncio.selector_events": _guard_loop_writes,
    "asyncio.sslproto": _guard_loop_tls,
    "asyncio.windows_events": _guard_windows_loop,
    "urllib3.connectionpool": _guard_urllib3,
    "httpcore": _guard_httpcore,
    "httpcore2": _guard_httpcore,
    "aiohttp.client": _guard_aiohttp,
    "botocore.client": _guard_botocore,
    "OpenSSL.SSL": _guard_openssl,
}
#: What a pad needs, whose steps follow each other in one process, and an installed tool, whose threads may be the project's.
_GUARDED_IN_A_PAD: dict[str, Callable[[ModuleType], None]] = {
    "threading": _guard_threads,
    "concurrent.futures.thread": _guard_pools,
    "multiprocessing.pool": _guard_worker_pools,
    "multiprocessing.process": _guard_workers,
}


class _GuardOnImport:
    """Guards a module in `guards` right after it runs. An import finder, without the base class, which is slow to load."""

    def __init__(self, guards: Mapping[str, Callable[[ModuleType], None]]) -> None:
        self._guards = guards
        self._finding: set[str] = set()

    def find_spec(self, fullname, path=None, target=None):
        guard = self._guards.get(fullname)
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


def _install(guards: Mapping[str, Callable[[ModuleType], None]]) -> None:
    if _state.installed:
        return
    _state.installed = True
    _state.pid, _state.main_thread = os.getpid(), get_ident()
    _guard_system()
    _guard_environment()
    for name, guard in guards.items():
        module = sys.modules.get(name)
        if module is not None:
            guard(module)
    sys.meta_path.insert(0, _GuardOnImport(guards))


def _credentials() -> dict[str, str]:
    return {name: value for name, value in os.environ.items() if name.startswith(_CREDENTIAL_PREFIX)}


def begin_cell(guard: CellGuard | None) -> None:
    """Set the guard for the cell about to run; None turns it off."""
    if guard is None and not _state.installed:
        return
    if not _state.installed:
        import tempfile

        _state.notes = os.path.join(tempfile.gettempdir(), f"anton-not-sent-{os.getpid()}-{os.urandom(8).hex()}")
    _install({**_GUARDED, **_GUARDED_IN_A_PAD})
    _state.boot = sys._getframe(1).f_code.co_filename
    _state.step = _Step(guard=guard, withheld={} if guard is None or guard.whole else _credentials())
    _settle()
    # Where a coroutine was made is told apart from where it runs only for a step with something to let out.
    if guard is not None and (guard.sends or guard.reads):
        sys.set_coroutine_origin_tracking_depth(1)
    elif sys.get_coroutine_origin_tracking_depth() == 1:
        sys.set_coroutine_origin_tracking_depth(0)


def cell_runs(compiled: CodeType, code: str) -> None:
    """What the cell runs: its compiled code, by which its lines are told from
    an earlier cell's, and its text, for a named send whose last line the card
    doesn't say. A call that spans lines may leave from any line of it."""
    step = _state.step
    if step is None or not step.on:
        return
    found = [compiled]
    for one in found:
        found += [held for held in one.co_consts if isinstance(held, CodeType)]
    step.codes = {id(one): one for one in found}
    if step.guard is None or all(send.end_line >= send.line for send in step.guard.sends):
        return
    import ast

    spans = [(node.lineno, node.end_lineno or node.lineno) for node in ast.walk(ast.parse(code))
             if isinstance(node, ast.stmt) and not hasattr(node, "body")]
    step.guard = replace(step.guard, sends=tuple(
        send if send.end_line >= send.line else
        replace(send, end_line=max((end for start, end in spans if start <= send.line <= end), default=send.line))
        for send in step.guard.sends))


def begin_program() -> None:
    """Guard a whole Python program that a step started. It may only read, and do what `_GUARD_NAME` holds."""
    _state.notes = os.environ.pop(_NOTES_NAME, "")
    guard = CellGuard.from_json(os.environ.pop(_GUARD_NAME, ""))
    tool = _installed_tool(filter(None, os.environ.pop(_CLEARED_NAME, "").split(os.pathsep)))
    # A process of a pool holds the credentials for its own code, and no more than the step hands them to what it starts.
    pooled = any(word == "--multiprocessing-fork" or "popen_loky" in word for word in getattr(sys, "orig_argv", sys.argv))
    _state.step = _Step(guard=guard, program=True, tool=tool, withheld=_credentials() if pooled else {})
    _install({**_GUARDED, **_GUARDED_IN_A_PAD} if tool else _GUARDED)
    # The program sees its import path as the step set it. What it starts gets the guard's folder again.
    rest = [part for part in os.environ.get("PYTHONPATH", "").split(os.pathsep) if part and part != _CHILD_FOLDER]
    if rest:
        os.environ["PYTHONPATH"] = os.pathsep.join(rest)
    else:
        os.environ.pop("PYTHONPATH", None)
    _settle()


# ── What the agent reads ──────────────────────────────────────────────────

_GROUPS: Any = getattr(builtins, "BaseExceptionGroup", ())  # Python 3.11's.


def refusal_in(error: BaseException | None) -> BaseException | None:
    """The refusal `error` is, holds, as a task group's error does, or comes
    from, as a library's own connection error does."""
    waiting, seen = [error], set()
    while waiting:
        one = waiting.pop(0)
        if one is None or id(one) in seen:
            continue
        if isinstance(one, (SendRefused, SendRefusedAsError)):
            return one
        seen.add(id(one))
        # Any error may have an attribute of that name, which holds what it likes.
        waiting += [*(one.exceptions if isinstance(one, _GROUPS) else ()), one.__cause__, one.__context__]
    return None


_ASKS_FOR_ONE = re.compile(r"missing|not (set|found|defined|provided)|unset|unbound|undefined|requir|KeyError|must be|empty", re.I)


def cell_notes(output: str) -> str:
    """What the agent needs to know after a cell whose `output`, its error
    included, doesn't say it: a send refused in a program or a thread whose
    error nobody read, or after the cell that made it ended, and a program
    that asked for a credential it wasn't given."""
    step = _state.step
    refused = [_Refused(step, what, how) for what, how in _programs_refused()]
    while _state.untold:
        refused.append(_state.untold.pop(0))
    untold: dict[tuple[bool, str], list[str]] = {}
    for one in dict.fromkeys(refused):
        late = one.step is not step
        if late or f"Not sent: {one.what}" not in output:
            untold.setdefault((late, one.how), []).append(one.what)
    notes = []
    for (late, how), said in sorted(untold.items()):
        whose = " An earlier step left it running, and it was stopped after that step ended." if late else ""
        notes.append(f"Not sent: {'; '.join(said)}.{whose} The user wasn't asked about it, since the check didn't see it. {_advice(how)}")
    if step is not None and step.withheld and (step.started_without or "KeyError" in output):
        # The step's own Python still reads each one, so a line that asks for it is a program's.
        asks = "\n".join(line for line in output.splitlines() if _ASKS_FOR_ONE.search(line))
        missing = sorted(name for name in step.withheld if name in asks)
        if missing:
            notes.append(
                f"A program this step started wasn't given {', '.join(missing)}. A saved connection's credential reaches a "
                "program only when the check can read that it only reads, or the user allows that program. Name the "
                "variable in the command itself, or make the call in the step's own Python."
            )
    return "\n".join(notes)


def _programs_refused() -> list[tuple[str, str]]:
    """What the programs this pad started refused since it last looked, and how the agent goes on."""
    if not _state.notes or not os.path.exists(_state.notes):
        return []
    found, taken = [], f"{_state.notes}.read"
    with contextlib.suppress(OSError, ValueError, TypeError):
        os.replace(_state.notes, taken)
        with open(taken, encoding="utf-8") as notes:
            for line in notes:
                what, how = json.loads(line)
                found.append((str(what), str(how)))
        os.unlink(taken)
    return found
