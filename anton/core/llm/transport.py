"""The HTTP client the model providers share, and its response-headers deadline.

A streamed model call answers in two steps: the provider sends its response
headers at once, then the events, which can take minutes to start while the
model thinks. Only the second wait can be long. A request that gets no headers
at all was written into a connection that is gone: a laptop that slept, a
Wi-Fi or VPN switch, a NAT that dropped the mapping. TCP keepalive does not
notice that case, because a socket with unacknowledged request bytes is
retransmitting, not idle, and retransmission can outlast the model-call
deadline. Without a bound of its own such a request waits out that whole
deadline and the turn ends as if the model never answered (ENG-4884).

``LLMClient`` marks the wait on a streamed call with
``stream_headers_deadline``. While it is set, the transport gives each HTTP
attempt that long to return its headers and otherwise abandons the attempt,
which closes its connection, and raises ``httpx.ReadTimeout``. Both SDKs retry
a timeout as a new request on a new connection, and a timeout that outlasts
their retries reaches the session as a retryable connection error. Calls made
outside that wait, non-streamed calls among them, whose headers come only with
the whole answer, are never bounded here.
"""

from __future__ import annotations

import asyncio
import contextlib
import socket
import urllib.request
from collections.abc import Iterator
from contextvars import ContextVar
from typing import TypeVar

import httpx2 as httpx

_Client = TypeVar("_Client", bound=httpx.AsyncClient)

_headers_deadline: ContextVar[float | None] = ContextVar(
    "anton_stream_headers_deadline", default=None
)


@contextlib.contextmanager
def stream_headers_deadline(seconds: float | None) -> Iterator[None]:
    """Bound each HTTP attempt made inside the block to ``seconds`` for its headers.

    None, 0 or less (or NaN) leaves the attempts unbounded.
    """
    token = _headers_deadline.set(seconds if seconds is not None and seconds > 0 else None)
    try:
        yield
    finally:
        _headers_deadline.reset(token)


class HeadersDeadlineTransport(httpx.AsyncBaseTransport):
    """Wraps a transport and enforces ``stream_headers_deadline`` on each attempt.

    ``handle_async_request`` returns once the response headers have arrived;
    the body is read afterwards, outside this bound.
    """

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self.inner = inner

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        seconds = _headers_deadline.get()
        if seconds is None:
            return await self.inner.handle_async_request(request)
        scope = asyncio.timeout(seconds)
        try:
            async with scope:
                return await self.inner.handle_async_request(request)
        except TimeoutError:
            # Only our own expiry becomes a read timeout. A TimeoutError from
            # inside stays itself, and an outside cancel stays a cancel.
            if scope.expired():
                raise httpx.ReadTimeout(
                    f"no response headers within {seconds:g}s", request=request
                ) from None
            raise

    async def aclose(self) -> None:
        await self.inner.aclose()


def keepalive_socket_options() -> list[tuple[int, int, int]]:
    # A model can think for minutes before its first byte. With no traffic on
    # the socket, NAT gateways and firewalls drop the idle connection.
    options = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    for name, value in (
        ("TCP_KEEPIDLE", 30),  # Linux
        ("TCP_KEEPALIVE", 30),  # macOS name for the idle time
        ("TCP_KEEPINTVL", 10),
        ("TCP_KEEPCNT", 6),
    ):
        if hasattr(socket, name):
            options.append((socket.IPPROTO_TCP, getattr(socket, name), value))
    return options


def model_http_client(client_cls: type[_Client], *, verify: bool = True) -> _Client:
    """An SDK's default HTTP client with TCP keepalive and the headers deadline.

    ``client_cls`` is the SDK's ``DefaultAsyncHttpxClient``, which carries its
    own timeout and redirect defaults.
    """
    # Only the schemes httpx routes through a proxy; NO_PROXY or FTP_PROXY alone keep keepalive on.
    proxies = urllib.request.getproxies()
    if any(proxies.get(scheme) for scheme in ("http", "https", "all")):
        # httpx applies HTTP(S)_PROXY and NO_PROXY only to a client without its
        # own transport, so a proxied setup keeps the SDK's plain client.
        return client_cls(verify=verify)
    transport = httpx.AsyncHTTPTransport(
        verify=verify,
        socket_options=keepalive_socket_options(),
        # The SDK's own pool size, which a custom transport would otherwise drop.
        limits=httpx.Limits(max_connections=1000, max_keepalive_connections=100),
    )
    return client_cls(transport=HeadersDeadlineTransport(transport), verify=verify)
