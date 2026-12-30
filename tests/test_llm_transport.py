"""The providers' shared HTTP client and its response-headers deadline (ENG-4884)."""

from __future__ import annotations

import asyncio
import socket
from unittest.mock import patch

import httpx2
import pytest

from anton.core.llm.transport import HeadersDeadlineTransport, stream_headers_deadline


class _SlowTransport(httpx2.AsyncBaseTransport):
    """Answers after ``delay`` seconds, like a server that holds its headers."""

    def __init__(self, delay: float) -> None:
        self.delay = delay
        self.closed = False

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(self.delay)
        return httpx2.Response(200, request=request)

    async def aclose(self) -> None:
        self.closed = True


def _request() -> httpx2.Request:
    return httpx2.Request("POST", "https://api.example/v1/chat/completions")


async def test_an_attempt_without_headers_in_time_is_a_read_timeout():
    transport = HeadersDeadlineTransport(_SlowTransport(delay=5))
    with stream_headers_deadline(0.05), pytest.raises(httpx2.ReadTimeout):
        await transport.handle_async_request(_request())


async def test_a_request_outside_a_streamed_wait_is_not_bounded():
    """Non-streamed calls get their headers only with the whole answer."""
    transport = HeadersDeadlineTransport(_SlowTransport(delay=0.2))
    response = await transport.handle_async_request(_request())
    assert response.status_code == 200


@pytest.mark.parametrize("seconds", [0, -1, None, float("nan")])
async def test_a_deadline_of_zero_or_less_is_off(seconds):
    transport = HeadersDeadlineTransport(_SlowTransport(delay=0.2))
    with stream_headers_deadline(seconds):
        response = await transport.handle_async_request(_request())
    assert response.status_code == 200


async def test_the_deadline_does_not_outlive_its_block():
    transport = HeadersDeadlineTransport(_SlowTransport(delay=0.2))
    with stream_headers_deadline(0.05):
        pass
    response = await transport.handle_async_request(_request())
    assert response.status_code == 200


async def test_closing_closes_the_inner_transport():
    inner = _SlowTransport(delay=0)
    await HeadersDeadlineTransport(inner).aclose()
    assert inner.closed


class TestAnthropicClient:
    def test_uses_keepalive_and_the_headers_deadline(self):
        from anton.core.llm.anthropic import AnthropicProvider

        with patch.dict("os.environ", clear=True):
            provider = AnthropicProvider(api_key="sk-ant-test")
        transport = provider._client._client._transport
        assert isinstance(transport, HeadersDeadlineTransport)
        pool = transport.inner._pool
        assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) in pool._socket_options
        assert pool._max_connections == 1000

    def test_an_environment_proxy_is_still_used(self):
        from anton.core.llm.anthropic import AnthropicProvider

        with patch.dict("os.environ", {"HTTPS_PROXY": "http://proxy.example:3128"}, clear=True):
            provider = AnthropicProvider(api_key="sk-ant-test")
        transport = provider._client._client._transport_for_url(
            httpx2.URL("https://api.anthropic.com/v1/messages")
        )
        assert type(transport._pool).__name__ == "AsyncHTTPProxy"


def test_the_setting_reaches_the_client():
    from anton.core.llm.client import LLMClient
    from anton.core.settings import CoreSettings

    with patch.dict("os.environ", {"ANTON_MODEL_RESPONSE_HEADERS_TIMEOUT_S": "45"}):
        settings = CoreSettings()
    assert settings.model_response_headers_timeout_s == 45
    assert LLMClient.__init__.__kwdefaults__["model_response_headers_timeout_s"] == 90.0
