"""One open MCP session, for the life of a turn.

Session lifetime is resolved by scope, not by adding infrastructure: a
session only needs to live for one turn's tool-calling sequence, so it's
opened near the top of the turn (see ``wiring.py``) and closed at turn end
— no session broker, no Redis, on either desktop or cloud, since both
already rebuild their whole ``ChatSession`` fresh every turn regardless.

Built on the official ``modelcontextprotocol`` Python SDK (v2 — ``mcp>=2,<3``
in pyproject.toml; v2 renamed ``FastMCP`` to ``MCPServer`` and replaced the
old in-memory test helper). Pass either a remote server (``url`` +
``access_token``, mandatory PKCE/S256 OAuth per HubSpot's own
``.well-known/oauth-authorization-server`` metadata — no Dynamic Client
Registration needed, it's a fixed client_id/secret model like every other
connector) or an in-process ``MCPServer``/``Server`` instance directly (the
SDK's own test pattern — no sockets, no threads, no subprocess).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
import time
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx2
import mcp
from mcp_types import INVALID_PARAMS, METHOD_NOT_FOUND
from mcp_types import Tool as McpTool

from anton.core.mcp.egress import ANSWERED_HERE, EgressGuard, check_server_url
from anton.core.mcp.errors import McpOutcomeUnknown, McpPermanentError, McpTokenRejected, classify_mcp_error

logger = logging.getLogger(__name__)

#: Recommended, not a hard gate (see ENG-1816 open questions): cloud turns
#: already pay a synchronous, blocking cost per connector (the turn-key
#: OAuth token fetch — anton/cloud_turn/__main__.py's own comment on that)
#: before this even lands. The initialize()+tools/list() round-trip stacks
#: directly on top. Log anything slower for a second look; re-measure again
#: once a real server (not a local reference/stub) is in the loop.
_SLOW_ROUND_TRIP_MS = 500.0

#: A server that never stops handing out a next cursor is cut off here.
_MAX_TOOL_PAGES = 20


#: What the SDK says for itself, as an error like any the server sends, when no answer came or it couldn't read the one that did.
_NOT_THE_SERVERS = re.compile(
    r"Connection closed|SSE stream ended|Request '[^']*' timed out|Failed to parse|Unexpected content type|server answered a request with 202|transport context")


def _answered(exc: BaseException) -> str:
    """The error a server sent back for a call, "" where it sent none."""
    return exc.message.strip() if isinstance(exc, mcp.MCPError) and not _NOT_THE_SERVERS.match(exc.message) else ""


@dataclass
class _Delivery:
    """How far one tool call got on the wire. The SDK reports every failure
    after the request was made as the same few errors, so this is noted by the
    HTTP client's own hooks."""

    posted: bool = False
    sent: bool = False  # Its bytes started to go out.
    unreached: bool = False  # No connection to the server opened for it.
    refused: bool = False  # The answer's status says the request was not taken.

    async def note_step(self, name: str, info: dict[str, Any]) -> None:  # noqa: ARG002 - the trace's contract
        """One step of the HTTP client, as `httpcore` names it to a request's `trace`."""
        if name.endswith("send_request_headers.started"):
            self.sent = True
        elif name in ("connection.connect_tcp.failed", "connection.start_tls.failed"):
            self.unreached = True


#: The tool call being made. The SDK sends each request in the context of the
#: call that made it, so calls that run at the same time keep their own.
_delivery: ContextVar[_Delivery | None] = ContextVar("mcp_tool_call_delivery", default=None)


def _is_tool_call(request: httpx2.Request) -> bool:
    """Whether `request` carries the call itself, not the notice that it was given up on."""
    try:
        return json.loads(request.content).get("method") == "tools/call"
    except (httpx2.RequestNotRead, ValueError, AttributeError):
        return False


async def _record_call(request: httpx2.Request) -> None:
    delivery = _delivery.get()
    if delivery is not None and _is_tool_call(request):
        delivery.posted = True
        request.extensions["trace"] = delivery.note_step


class McpSession:
    """An open session against one MCP server.

    Use as an async context manager::

        async with McpSession(url=url, access_token=token) as mcp_session:
            tools = await mcp_session.list_tools()
            content, is_error = await mcp_session.call_tool(name, args)

    Exactly one of `url` or `server` must be given. `server` is for tests —
    an in-process `MCPServer`/`Server` instance connects directly, with no
    network involved at all.

    `guarded=True` is for a server URL a user chose: the URL must pass
    `check_server_url`, every request goes only to a public address checked
    at that moment, environment proxies are ignored, and a refusal raises
    `McpEgressBlocked`. `egress_guard` replaces the default guard in tests.
    """

    def __init__(
        self,
        *,
        url: str | None = None,
        access_token: str | None = None,
        server: Any | None = None,
        read_timeout_seconds: float = 30.0,
        guarded: bool = False,
        egress_guard: EgressGuard | None = None,
    ) -> None:
        if (url is None) == (server is None):
            raise ValueError("McpSession needs exactly one of `url` or `server`")
        if (guarded or egress_guard is not None) and url is None:
            raise ValueError("A guarded McpSession needs a `url`")
        self._url = url
        self._access_token = access_token
        self._server = server
        self._read_timeout_seconds = read_timeout_seconds
        self._egress = egress_guard or (EgressGuard() if guarded else None)
        self._http_client: httpx2.AsyncClient | None = None
        self._client: mcp.Client | None = None
        # The SDK turns any HTTP 4xx into a JSON-RPC error with no status on
        # it, so a 401/403 is recorded off the wire to tell a rejected token
        # from an outage.
        self._rejected_status: int | None = None

    async def _record_status(self, response: Any) -> None:
        if response.status_code in (401, 403):
            self._rejected_status = response.status_code
        delivery = _delivery.get()
        not_taken = 300 <= response.status_code < 500 or ANSWERED_HERE in response.extensions
        if delivery is not None and not_taken and _is_tool_call(response.request):
            delivery.refused = True

    def _may_have_acted(self, delivery: _Delivery, exc: BaseException) -> bool:
        """Whether the server may have run a call that failed with `exc`."""
        if isinstance(exc, mcp.MCPError) and exc.code in (INVALID_PARAMS, METHOD_NOT_FOUND):
            return False
        if delivery.refused or (delivery.unreached and not delivery.sent):
            return False
        # A call to a server in this process makes no request to watch.
        return delivery.posted or self._server is not None

    def _raise_if_rejected(self, exc: BaseException) -> None:
        if self._rejected_status is not None:
            raise McpTokenRejected(self._rejected_status) from exc

    @property
    def guarded(self) -> bool:
        """True for a session to a server URL a user chose."""
        return self._egress is not None

    def _raise_if_refused(self, exc: BaseException | None = None) -> None:
        """Raise the guard's recorded refusal, if any, ahead of any other error."""
        if self._egress is not None and self._egress.refused is not None:
            raise self._egress.refused from exc

    async def __aenter__(self) -> "McpSession":
        await self._connect()
        return self

    async def _connect(self) -> None:
        if self._server is not None:
            target: Any = self._server
        else:
            headers = {"Authorization": f"Bearer {self._access_token}"} if self._access_token else {}
            event_hooks = {"request": [_record_call], "response": [self._record_status]}
            if self._egress is not None:
                self._raise_if_refused()
                host, port = check_server_url(self._url)
                self._http_client = httpx2.AsyncClient(
                    headers=headers,
                    event_hooks=event_hooks,
                    transport=self._egress.transport(host, port),
                    trust_env=False,
                )
            else:
                self._http_client = httpx2.AsyncClient(headers=headers, event_hooks=event_hooks)
            from mcp.client.streamable_http import streamable_http_client

            target = streamable_http_client(self._url, http_client=self._http_client)

        client = mcp.Client(
            target, raise_exceptions=True, read_timeout_seconds=self._read_timeout_seconds
        )
        started = time.monotonic()
        self._rejected_status = None
        try:
            await client.__aenter__()
        except Exception as exc:
            if self._http_client is not None:
                await self._http_client.aclose()
            self._raise_if_refused(exc)
            self._raise_if_rejected(exc)
            raise
        self._log_round_trip("initialize()", started)
        self._client = client

    async def _reconnect(self) -> None:
        """Close the dead client (best-effort) and open a fresh one against
        the same target/token. Required, not optional, for `call_tool`'s
        retry: once one task in a session's transport task group has failed,
        the whole group — and the `Client` built on it — is unusable, so
        simply calling `call_tool()` again on the same object cannot
        succeed."""
        if self._client is not None:
            try:
                await self._client.__aexit__(None, None, None)
            except Exception:
                log_session_failure(logger, self, "McpSession: error closing the dead client before reconnecting")
        if self._http_client is not None:
            try:
                await self._http_client.aclose()
            except Exception:
                log_session_failure(logger, self, "McpSession: error closing the dead http client before reconnecting")
        self._client = None
        self._http_client = None
        await self._connect()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Tear down the session. A cleanup failure here must never replace
        or mask an exception already propagating out of the `async with`
        block — the underlying SDK's in-process transport wraps teardown
        errors in an `ExceptionGroup` when exiting mid-exception, which would
        otherwise turn a clean, catchable error (e.g. `call_mcp_tool`'s
        `RuntimeError` on a tool-level failure) into an opaque group a caller
        can't match on. Swallow (log-only) a cleanup error when one is
        already in flight; let it propagate normally otherwise."""
        try:
            if self._client is not None:
                await self._client.__aexit__(exc_type, exc, tb)
        except Exception:
            if exc_type is not None:
                log_session_failure(
                    logger, self, "McpSession: error closing session while another exception was propagating"
                )
            else:
                raise
        finally:
            if self._http_client is not None:
                await self._http_client.aclose()
            self._client = None

    async def list_tools(self) -> list[McpTool]:
        """List every tool this server advertises, unfiltered, following the
        server's page cursor for at most `_MAX_TOOL_PAGES` pages."""
        client = self._require_client()
        self._raise_if_refused()
        started = time.monotonic()
        tools: list[McpTool] = []
        cursor: str | None = None
        for _ in range(_MAX_TOOL_PAGES):
            self._rejected_status = None
            try:
                result = await client.list_tools(cursor=cursor)
            except Exception as exc:
                self._raise_if_refused(exc)
                self._raise_if_rejected(exc)
                raise
            tools.extend(result.tools)
            cursor = result.next_cursor
            if not cursor:
                break
        else:
            logger.warning("MCP tools/list(): stopped after %d pages", _MAX_TOOL_PAGES)
        self._log_round_trip("tools/list()", started)
        return tools

    async def call_tool(
        self, name: str, arguments: dict[str, Any], *, only_reads: bool = False
    ) -> tuple[str | list[dict], bool]:
        """Call one tool. Returns (content, is_error).

        `is_error=True` means the *tool itself* reported a failure (per the
        MCP spec, that's how a tool-originated error is meant to surface —
        inside a normal result, not as a protocol-level exception) — the
        caller decides what that means for its own retry/resilience
        bookkeeping (see registry.py's handler wrapper).

        A transport/protocol-level failure gets one retry against a FRESH
        session (same stored token) before a `McpPermanentError`/
        `McpTransientError` reaches the caller — mirrors the OAuth refresh
        path's own permanent-vs-transient split (see errors.py). A fresh
        session, not just a fresh call on the same one, is required: once
        one task in the transport's task group has failed, the whole group —
        and the `Client` built on it — is unusable. A permanent failure
        (rejected/expired token) is never retried.

        `only_reads` says the tool changes nothing (`access.only_reads`). Any
        other call is repeated only when the server can't have run it: no
        connection opened, no request was made on a dead session, or the
        server refused the request. When it may have run, as after a timeout
        or a lost connection, `McpOutcomeUnknown` is raised instead, and the
        next call reconnects if it has to.

        Verified by hand (ENG-1816): killing the server mid-session surfaces
        here as anything from a plain `httpx2.ConnectError` to an
        `asyncio.CancelledError`/`ExceptionGroup`, depending on which of the
        transport's own background tasks (the streamable-HTTP transport
        holds a long-lived background reader) noticed the failure first —
        both shapes were reproduced across otherwise-identical runs. The
        non-`Exception` shapes are still retried once the same way, but if
        the retry also fails, the ORIGINAL exception is re-raised as-is
        rather than being disguised as `McpTransientError` — real task
        cancellation (e.g. the whole turn being cancelled) must never be
        silently swallowed into a business-logic failure.

        That last guarantee only covers the case where retrying doesn't
        help. A `CancelledError` can also mean the *caller's own* task was
        actually cancelled (a real timeout or shutdown) rather than a
        `CancelledError` merely leaking up from a sibling task inside the
        SDK's own transport task group dying for an unrelated reason — and
        those two cases must never be handled the same way: retrying after
        real cancellation would silently absorb it, so the retry appears to
        just "run a bit longer" instead of stopping, exactly the failure
        mode this method's own docstring promises never happens.
        `asyncio.Task.cancelling()` (3.11+) is the sanctioned way to tell
        them apart — it counts actual `cancel()` calls against the current
        task, 0 for a leaked child-task `CancelledError`, >=1 for a real
        one — verified empirically both ways before relying on it. A real
        cancellation is re-raised immediately, no retry attempted.

        A guarded session's recorded refusal is raised as `McpEgressBlocked`
        ahead of any classification and is never retried; only a real
        cancellation takes precedence over it.
        """
        last_error: BaseException | None = None
        for attempt in (1, 2):
            self._raise_if_refused()
            self._rejected_status = None
            delivery = _Delivery()
            current = _delivery.set(delivery)
            try:
                result = await self._require_client().call_tool(name, arguments)
                return _flatten_content(result.content), result.is_error
            except (KeyboardInterrupt, SystemExit, GeneratorExit):
                raise
            except BaseException as exc:  # noqa: BLE001 - reclassified/reraised below
                current_task = asyncio.current_task()
                if not isinstance(exc, Exception) and current_task is not None and current_task.cancelling() > 0:
                    raise
                classified = classify_mcp_error(exc) if isinstance(exc, Exception) else exc
                if not only_reads and not isinstance(classified, McpPermanentError) and self._may_have_acted(delivery, exc):
                    # Ahead of a rejected token or a refused address, which another request may have met.
                    answered = _answered(exc)
                    raise McpOutcomeUnknown(f"MCP tool {name} got {'an error' if answered else 'no answer'}", answered=answered) from exc
                self._raise_if_refused(exc)
                if isinstance(exc, Exception):
                    self._raise_if_rejected(exc)
                    if isinstance(classified, McpPermanentError):
                        raise classified from exc
                last_error = classified
                if attempt == 2:
                    break
                logger.info(
                    "MCP tool %s: transport failure, reconnecting and retrying once: %s",
                    name,
                    type(last_error).__name__ if self.guarded else last_error,
                )
                try:
                    await self._reconnect()
                except Exception:
                    log_session_failure(logger, self, "MCP tool %s: reconnect failed after a transport failure", name)
                    break
            finally:
                _delivery.reset(current)
        assert last_error is not None
        raise last_error

    def _require_client(self) -> mcp.Client:
        if self._client is None:
            raise RuntimeError("McpSession used outside its `async with` block")
        return self._client

    def _log_round_trip(self, label: str, started: float) -> None:
        elapsed_ms = (time.monotonic() - started) * 1000
        log = logger.warning if elapsed_ms > _SLOW_ROUND_TRIP_MS else logger.info
        # A user-chosen URL may carry a secret in its path, so only its host is logged.
        if self._egress is not None:
            target = f"host={urlsplit(self._url or '').hostname}"
        else:
            target = f"url={self._url or '<in-process>'}"
        log("MCP %s took %.0fms (%s)", label, elapsed_ms, target)


def log_session_failure(log: logging.Logger, session: McpSession, message: str, *args: object) -> None:
    """Log the exception being handled for `session`.

    A guarded session logs only the exception's type, with no message or
    traceback: httpx errors carry the full request URL, and a user's server
    URL may hold a secret in its path. Other sessions log as before.
    """
    if not session.guarded:
        log.exception(message, *args)
        return
    exc = sys.exc_info()[1]
    log.warning(message + " (%s)", *args, type(exc).__name__ if exc is not None else "no exception")


def _flatten_content(blocks: list[Any]) -> str | list[dict]:
    """Reduce a CallToolResult's content blocks to anton's ToolDef handler
    contract (str | list[dict]): plain text collapses to one string (the
    common case); anything with a non-text block is left as a list of dicts
    so no content is silently dropped."""
    if all(getattr(block, "type", None) == "text" for block in blocks):
        return "\n".join(getattr(block, "text", "") for block in blocks)
    return [block.model_dump(by_alias=True) for block in blocks]
