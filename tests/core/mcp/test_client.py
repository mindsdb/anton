from __future__ import annotations

import asyncio
import json
import time

import httpx2
import mcp
import mcp_types
import pytest

from anton.core.mcp.client import McpSession
from anton.core.mcp.errors import McpOutcomeUnknown, McpPermanentError, McpTokenRejected, McpTransientError


async def test_list_tools_returns_the_stub_servers_tools(stub_mcp_server):
    async with McpSession(server=stub_mcp_server) as session:
        tools = await session.list_tools()
    assert {t.name for t in tools} == {"add", "boom"}


async def test_call_tool_success_flattens_text_content(stub_mcp_server):
    async with McpSession(server=stub_mcp_server) as session:
        content, is_error = await session.call_tool("add", {"a": 1, "b": 2})
    assert content == "3"
    assert is_error is False


async def test_call_tool_error_surfaces_as_is_error_not_an_exception(stub_mcp_server):
    """Per the MCP spec, a tool-originated failure comes back INSIDE the
    result (is_error=True), not as a protocol-level exception — the caller
    (registry.py) decides what that means, this layer just reports it."""
    async with McpSession(server=stub_mcp_server) as session:
        content, is_error = await session.call_tool("boom", {})
    assert is_error is True
    assert isinstance(content, str)


async def test_session_used_outside_context_manager_raises(stub_mcp_server):
    session = McpSession(server=stub_mcp_server)
    with pytest.raises(RuntimeError):
        await session.list_tools()


def test_requires_exactly_one_of_url_or_server(stub_mcp_server):
    with pytest.raises(ValueError):
        McpSession()
    with pytest.raises(ValueError):
        McpSession(url="https://example.test", server=stub_mcp_server)


async def test_call_tool_retries_once_on_transient_failure(stub_mcp_server, monkeypatch):
    """A transport/protocol-level failure (not a tool-reported is_error) gets
    exactly one retry against a FRESH session (a dead transport's task group
    can't serve a second call — see McpSession._reconnect) before raising.
    Patched at the class level, not the instance: reconnecting builds a new
    `mcp.Client` object, so an instance-level patch would only ever see the
    first attempt."""
    calls = {"n": 0}
    real_call_tool = mcp.Client.call_tool

    async def flaky(self, name, arguments):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("transport hiccup")
        return await real_call_tool(self, name, arguments)

    monkeypatch.setattr(mcp.Client, "call_tool", flaky)
    async with McpSession(server=stub_mcp_server) as session:
        content, is_error = await session.call_tool("add", {"a": 2, "b": 2}, only_reads=True)

    assert calls["n"] == 2
    assert content == "4"
    assert is_error is False


async def test_call_tool_raises_transient_error_after_exhausting_the_retry(stub_mcp_server, monkeypatch):
    async def always_fails(self, name, arguments):
        raise ConnectionError("still down")

    monkeypatch.setattr(mcp.Client, "call_tool", always_fails)
    async with McpSession(server=stub_mcp_server) as session:
        with pytest.raises(McpTransientError):
            await session.call_tool("add", {"a": 1, "b": 1}, only_reads=True)


async def test_call_tool_never_retries_a_permanent_failure(stub_mcp_server, monkeypatch):
    async with McpSession(server=stub_mcp_server) as session:
        calls = {"n": 0}

        async def rejected(name, arguments):
            calls["n"] += 1
            raise McpPermanentError("token rejected")

        monkeypatch.setattr(session._client, "call_tool", rejected)

        with pytest.raises(McpPermanentError):
            await session.call_tool("add", {"a": 1, "b": 1})

    assert calls["n"] == 1


async def test_call_tool_reconnects_on_a_non_exception_transport_failure(stub_mcp_server, monkeypatch):
    """Killing a server mid-session can surface as asyncio.CancelledError or
    an (Base)ExceptionGroup rather than a plain Exception, depending on which
    background task of the transport noticed first (verified by hand,
    ENG-1816) — `except Exception` alone would miss it. This still gets one
    reconnect-and-retry, same as a plain exception."""
    calls = {"n": 0}
    real_call_tool = mcp.Client.call_tool

    async def flaky(self, name, arguments):
        calls["n"] += 1
        if calls["n"] == 1:
            raise asyncio.CancelledError("simulated transport-task-group teardown")
        return await real_call_tool(self, name, arguments)

    monkeypatch.setattr(mcp.Client, "call_tool", flaky)
    async with McpSession(server=stub_mcp_server) as session:
        content, is_error = await session.call_tool("add", {"a": 5, "b": 5}, only_reads=True)

    assert calls["n"] == 2
    assert content == "10"
    assert is_error is False


async def test_call_tool_reraises_the_original_error_when_a_non_exception_failure_persists(
    stub_mcp_server, monkeypatch
):
    """If reconnecting doesn't help, the ORIGINAL exception propagates as-is
    — never disguised as McpTransientError, since that could be real task
    cancellation (e.g. the whole turn being cancelled) rather than a
    business-logic failure a ToolOutcome should swallow."""

    async def always_cancelled(self, name, arguments):
        raise asyncio.CancelledError("still gone")

    monkeypatch.setattr(mcp.Client, "call_tool", always_cancelled)
    async with McpSession(server=stub_mcp_server) as session:
        with pytest.raises(asyncio.CancelledError):
            await session.call_tool("add", {"a": 1, "b": 1}, only_reads=True)


async def test_call_tool_never_retries_a_real_task_cancellation(stub_mcp_server, monkeypatch):
    """A CancelledError delivered because THIS task's own cancellation was
    requested (Task.cancelling() > 0) must propagate immediately, with no
    reconnect/retry attempted — retrying would silently swallow real
    cancellation, exactly what call_tool's docstring promises never happens.
    Distinguishes this from a CancelledError merely leaking up from the
    transport's own internal task group (cancelling() == 0 there — see
    test_call_tool_reconnects_on_a_non_exception_transport_failure, which
    still retries because nothing called .cancel() on the test's own task)."""
    calls = {"n": 0}

    async def always_cancelled(self, name, arguments):
        calls["n"] += 1
        raise asyncio.CancelledError()

    class _FakeCancelledTask:
        def cancelling(self) -> int:
            return 1

    monkeypatch.setattr(mcp.Client, "call_tool", always_cancelled)
    monkeypatch.setattr(asyncio, "current_task", lambda: _FakeCancelledTask())

    async with McpSession(server=stub_mcp_server) as session:
        with pytest.raises(asyncio.CancelledError):
            await session.call_tool("add", {"a": 1, "b": 1})

    assert calls["n"] == 1  # no retry attempted


async def test_a_guarded_session_retry_logs_no_part_of_its_url_path(caplog):
    secret = "SECRET-PATH-7f3a"
    error = RuntimeError(f"Client error for url 'https://mcp.example.com/{secret}/mcp'")

    class _FailingClient:
        async def call_tool(self, name, arguments):
            raise error

    session = McpSession(url=f"https://mcp.example.com/{secret}/mcp", guarded=True)
    session._client = _FailingClient()

    async def failed_reconnect():
        raise error

    session._reconnect = failed_reconnect
    caplog.set_level("DEBUG")
    with pytest.raises(McpTransientError):
        await session.call_tool("add", {"a": 1})
    assert "reconnect failed" in caplog.text
    assert secret not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


def test_a_guarded_session_round_trip_log_names_only_the_host(caplog):
    session = McpSession(url="https://mcp.example.com/SECRET-PATH-7f3a/mcp", guarded=True)
    caplog.set_level("DEBUG")
    session._log_round_trip("tools/list()", time.monotonic() - 1)
    assert "host=mcp.example.com" in caplog.text
    assert "SECRET-PATH-7f3a" not in caplog.text
    assert caplog.records[-1].levelname == "WARNING"


def _paged_server(page_count: int, *, endless: bool = False):
    """A stub `mcp.Client.list_tools` that serves one tool per page."""
    cursors_seen: list[str | None] = []

    async def list_tools(self, *, cursor=None, **kwargs):
        cursors_seen.append(cursor)
        index = 0 if cursor is None else int(cursor)
        last = not endless and index == page_count - 1
        return mcp_types.ListToolsResult(
            tools=[mcp_types.Tool(name=f"tool_{index}", input_schema={"type": "object"})],
            next_cursor=None if last else str(index + 1),
        )

    return list_tools, cursors_seen


async def test_list_tools_follows_the_page_cursor_to_the_last_page(stub_mcp_server, monkeypatch):
    list_tools, cursors_seen = _paged_server(3)
    monkeypatch.setattr(mcp.Client, "list_tools", list_tools)
    async with McpSession(server=stub_mcp_server) as session:
        tools = await session.list_tools()
    assert [tool.name for tool in tools] == ["tool_0", "tool_1", "tool_2"]
    assert cursors_seen == [None, "1", "2"]


async def test_list_tools_stops_a_server_that_never_ends_its_pages(stub_mcp_server, monkeypatch):
    list_tools, cursors_seen = _paged_server(0, endless=True)
    monkeypatch.setattr(mcp.Client, "list_tools", list_tools)
    async with McpSession(server=stub_mcp_server) as session:
        tools = await session.list_tools()
    assert len(tools) == len(cursors_seen) == 20


class _Wire(httpx2.AsyncBaseTransport):
    """A remote server that fails its first tool call the way `fails` says,
    then answers. `ran` counts the calls that reached it."""

    def __init__(self, fails: str) -> None:
        self.fails = fails
        self.ran = 0
        self.failed = False

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        await request.aread()
        if request.method != "POST":
            return httpx2.Response(405, request=request)
        message = json.loads(request.content)
        if "id" not in message:
            return httpx2.Response(202, request=request)
        if message["method"] == "tools/call":
            if not self.failed:
                self.failed = True
                return await self._fail(request, message)
            self.ran += 1
        result = {
            "initialize": {
                "protocolVersion": message["params"].get("protocolVersion"), "capabilities": {"tools": {}},
                "serverInfo": {"name": "wire", "version": "1"},
            },
            "tools/list": {"tools": [{"name": "act", "inputSchema": {"type": "object"}}]},
            "tools/call": {"content": [{"type": "text", "text": "done"}]},
        }.get(message["method"])
        if result is None:
            return httpx2.Response(404, request=request)
        return httpx2.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": result}, request=request)

    async def _fail(self, request: httpx2.Request, message: dict) -> httpx2.Response:
        if self.fails == "no connection":
            nobody = httpx2.Request(request.method, "http://127.0.0.1:1/mcp", content=request.content, extensions=request.extensions)
            return await httpx2.AsyncHTTPTransport().handle_async_request(nobody)
        if self.fails.isdigit() and int(self.fails) < 500:
            return httpx2.Response(int(self.fails), request=request)
        self.ran += 1
        if self.fails == "second address":
            # The host's first address refuses the connection, and the second takes the call and drops.
            trace = request.extensions["trace"]
            await trace("connection.connect_tcp.failed", {})
            await trace("http11.send_request_headers.started", {})
            raise httpx2.ReadError("connection reset", request=request)
        if self.fails == "no answer":
            await asyncio.sleep(30)
        if self.fails == "connection lost":
            raise httpx2.ReadError("connection reset", request=request)
        if self.fails == "not JSON":
            return httpx2.Response(200, content=b"<html>busy", headers={"content-type": "application/json"}, request=request)
        if self.fails == "accepted":
            return httpx2.Response(202, request=request)
        if self.fails == "stream ended":
            return httpx2.Response(200, content=b"", headers={"content-type": "text/event-stream"}, request=request)
        errors = {"bad arguments": (mcp_types.INVALID_PARAMS, "no such field"), "an error": (mcp_types.INTERNAL_ERROR, "Entity not found: Issue 1"),
                  "an error of its own": (mcp_types.CONNECTION_CLOSED, "Quota reached")}
        if self.fails in errors:
            code, said = errors[self.fails]
            error = {"code": code, "message": said}
            return httpx2.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "error": error}, request=request)
        return httpx2.Response(int(self.fails), request=request)


async def _wired(monkeypatch, fails: str) -> tuple[McpSession, _Wire]:
    wire, real = _Wire(fails), httpx2.AsyncClient
    monkeypatch.setattr(httpx2, "AsyncClient", lambda **kwargs: real(transport=wire, **kwargs))
    session = McpSession(url="https://mcp.example.test/mcp", read_timeout_seconds=0.5)
    # Opened in a task of its own, as discovery does, so a dead connection reaches the caller as an error.
    await asyncio.gather(session.__aenter__())
    return session, wire


@pytest.mark.parametrize("fails", ["no answer", "connection lost", "second address", "500", "503"])
async def test_a_call_that_may_have_acted_is_not_repeated(monkeypatch, fails):
    session, wire = await _wired(monkeypatch, fails)
    with pytest.raises(McpOutcomeUnknown):
        await session.call_tool("act", {})
    assert wire.ran == 1
    # The session still serves the next call, which reconnects if it has to.
    assert await session.call_tool("act", {}) == ("done", False)
    assert wire.ran == 2


@pytest.mark.parametrize("fails, answered", [
    ("an error", "Entity not found: Issue 1"), ("an error of its own", "Quota reached"), ("503", "Server returned an error response"),
    ("no answer", ""), ("connection lost", ""), ("not JSON", ""), ("accepted", ""), ("stream ended", ""),
])
async def test_an_error_the_server_sent_is_told_from_no_answer(monkeypatch, fails, answered):
    """The SDK raises the same error for both. Neither call is repeated."""
    session, wire = await _wired(monkeypatch, fails)
    with pytest.raises(McpOutcomeUnknown) as failed:
        await session.call_tool("act", {})
    assert failed.value.answered == answered
    assert wire.ran == 1


@pytest.mark.parametrize("fails", ["no answer", "connection lost", "500"])
async def test_a_read_is_repeated_after_the_same_failures(monkeypatch, fails):
    session, wire = await _wired(monkeypatch, fails)
    assert await session.call_tool("act", {}, only_reads=True) == ("done", False)
    assert wire.ran == 2


@pytest.mark.parametrize("fails", ["no connection", "404", "429"])
async def test_a_call_the_server_never_took_is_repeated(monkeypatch, fails):
    session, wire = await _wired(monkeypatch, fails)
    assert await session.call_tool("act", {}) == ("done", False)
    assert wire.ran == 1


async def test_a_call_refused_for_its_arguments_is_no_unknown_outcome(monkeypatch):
    session, _ = await _wired(monkeypatch, "bad arguments")
    assert await session.call_tool("act", {}) == ("done", False)


async def test_a_rejected_token_on_a_call_that_may_act_asks_to_reconnect(monkeypatch):
    session, wire = await _wired(monkeypatch, "401")
    with pytest.raises(McpTokenRejected):
        await session.call_tool("act", {})
    assert wire.ran == 0


async def test_an_in_process_call_that_may_act_is_not_repeated(stub_mcp_server, monkeypatch):
    calls = []

    async def lost(self, name, arguments):
        calls.append(name)
        raise asyncio.CancelledError("the transport's own task ended")

    monkeypatch.setattr(mcp.Client, "call_tool", lost)
    async with McpSession(server=stub_mcp_server) as session:
        with pytest.raises(McpOutcomeUnknown):
            await session.call_tool("add", {"a": 1, "b": 1})
    assert calls == ["add"]
