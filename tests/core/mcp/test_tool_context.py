import asyncio
import json

import pytest
from mcp_types import ToolAnnotations

from anton.core.datasources.data_vault import LocalDataVault
from anton.core.mcp import tool_context, wiring
from anton.core.mcp.client import McpSession
from anton.core.mcp.tool_context import describe_mcp_tool_context_async
from anton.core.tools.registry import ToolRegistry


@pytest.fixture
def sessions(monkeypatch, stub_mcp_server):
    @stub_mcp_server.tool(annotations=ToolAnnotations(read_only_hint=True))
    def search(query: str) -> str:
        """Find café records matching a query."""
        return query

    opened = []
    closed = []

    class Session(McpSession):
        async def __aenter__(self):
            await super().__aenter__()
            opened.append(self)
            return self

        async def __aexit__(self, *args):
            try:
                await super().__aexit__(*args)
            finally:
                closed.append(self)

    monkeypatch.setattr(wiring, "McpSession", lambda **kwargs: Session(server=stub_mcp_server))
    return opened, closed


async def test_context_matches_the_definitions_registered_for_a_turn(tmp_path, sessions, stub_mcp_server, monkeypatch):
    vault = LocalDataVault(tmp_path)
    for name in ("team", "personal"):
        vault.save("hubspot", name, {"_method": "mcp", "_access_mode": "write", "access_token": "test"})
    vault.save("custom_mcp", "docs", {
        "_method": "mcp", "_server_url": "https://mcp.example.com/mcp",
        "_allowed_tools": '["search", "add"]', "_access_mode": "read",
    })
    vault.save("slack", "disabled", {"_method": "mcp", "_access_mode": "none", "access_token": "test"})
    vault.save("notion", "other", {"_method": "oauth"})
    connections = vault.list_connections()
    rows = await describe_mcp_tool_context_async(vault, connections)
    opened, closed = sessions
    assert len(opened) == len(closed) == 4
    assert set(opened) == set(closed)

    # Replay the same server listing through the long-lived turn discovery path.
    async with McpSession(server=stub_mcp_server) as server:
        listing = await server.list_tools()

    class TurnSession:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def list_tools(self):
            return listing

    monkeypatch.setattr(wiring, "McpSession", TurnSession)
    defs, live_sessions = await wiring.discover_mcp_tools_async(vault, connections)
    registry = ToolRegistry()
    try:
        for tool in defs:
            registry.register_tool(tool)
        wire = registry.dump()
    finally:
        await wiring.close_mcp_sessions(live_sessions)

    assert [(r["engine"], r["name"]) for r in rows] == [
        (c["engine"], c["name"]) for c in connections if c["engine"] != "notion"
    ]
    by_name = {r["name"]: r for r in rows}
    assert [t["name"] for t in by_name["docs"]["tools"]] == ["custom_mcp__docs__search"]
    for name in ("team", "personal"):
        assert {t["name"] for t in by_name[name]["tools"]} == {
            f"hubspot__{name}__{tool}" for tool in ("add", "boom", "search")
        }
    assert by_name["disabled"]["tools"] == []
    assert all(r["error"] is None for r in rows)
    assert [t for r in rows for t in r["tools"]] == [
        {"name": d["name"], "description": d["description"],
         "est_tokens": len(json.dumps(d, ensure_ascii=False)) // 3 + 1}
        for d in wire
    ]
    assert all(r["est_tokens"] == sum(t["est_tokens"] for t in r["tools"]) for r in rows)


@pytest.mark.parametrize("close_fails", [False, True])
async def test_list_failure_is_local_to_the_connection(tmp_path, sessions, monkeypatch, close_fails):
    vault = LocalDataVault(tmp_path)
    for name, mode in (("failed", "write"), ("disabled", "none")):
        vault.save("hubspot", name, {"_method": "mcp", "_access_mode": mode, "access_token": "test"})

    async def fail(session):
        raise RuntimeError("internal transport detail")

    if close_fails:
        close = McpSession.__aexit__

        async def fail_after_close(session, *args):
            await close(session, *args)
            raise RuntimeError("transport closed with an error")

        monkeypatch.setattr(McpSession, "__aexit__", fail_after_close)
    monkeypatch.setattr(McpSession, "list_tools", fail)
    rows = await describe_mcp_tool_context_async(vault, vault.list_connections())
    by_name = {r["name"]: r for r in rows}
    assert by_name["failed"] == {
        "engine": "hubspot", "name": "failed", "tools": [], "est_tokens": 0, "error": "unavailable",
    }
    assert by_name["disabled"]["error"] is None
    opened, closed = sessions
    assert len(opened) == len(closed) == 2
    assert set(opened) == set(closed)


@pytest.mark.parametrize("operation", ["__aenter__", "list_tools"])
async def test_cancelling_discovery_closes_the_session(tmp_path, sessions, monkeypatch, operation):
    vault = LocalDataVault(tmp_path)
    vault.save("hubspot", "team", {"_method": "mcp", "_access_mode": "write", "access_token": "test"})
    pending = asyncio.Event()
    enter = McpSession.__aenter__

    async def wait_for_cancel(session):
        if operation == "__aenter__":
            await enter(session)
        pending.set()
        await asyncio.Future()

    monkeypatch.setattr(McpSession, operation, wait_for_cancel)
    task = asyncio.create_task(describe_mcp_tool_context_async(vault, vault.list_connections()))
    await asyncio.wait_for(pending.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    _, closed = sessions
    assert len(closed) == 1


async def test_a_server_that_never_answers_is_unavailable_after_the_limit_and_its_peer_lists(
    tmp_path, sessions, monkeypatch
):
    vault = LocalDataVault(tmp_path)
    vault.save("hubspot", "silent", {"_method": "mcp", "_access_mode": "write", "access_token": "silent"})
    vault.save("hubspot", "good", {"_method": "mcp", "_access_mode": "write", "access_token": "good"})
    make_session = wiring.McpSession
    silent = set()

    def factory(**kwargs):
        session = make_session(**kwargs)
        if kwargs.get("access_token") == "silent":
            silent.add(session)
        return session

    list_tools = McpSession.list_tools

    async def never_answers_when_silent(session):
        if session in silent:
            await asyncio.Future()
        return await list_tools(session)

    monkeypatch.setattr(wiring, "McpSession", factory)
    monkeypatch.setattr(McpSession, "list_tools", never_answers_when_silent)
    monkeypatch.setattr(tool_context, "TOOL_CONTEXT_TIMEOUT_SECONDS", 0.2)
    rows = await asyncio.wait_for(describe_mcp_tool_context_async(vault, vault.list_connections()), timeout=5)
    by_name = {r["name"]: r for r in rows}
    assert by_name["silent"] == {
        "engine": "hubspot", "name": "silent", "tools": [], "est_tokens": 0, "error": "unavailable",
    }
    assert by_name["good"]["error"] is None
    assert by_name["good"]["tools"]
    opened, closed = sessions
    assert len(opened) == len(closed) == 2
    assert set(opened) == set(closed)


@pytest.mark.parametrize("broken", ["load", "allowed_tools"])
async def test_a_record_that_will_not_load_is_unavailable_and_its_peers_still_list(
    tmp_path, sessions, monkeypatch, caplog, broken
):
    planted = "sk-live-PLANTED-123"
    vault = LocalDataVault(tmp_path)
    vault.save("hubspot", "good", {"_method": "mcp", "_access_mode": "write", "access_token": "test"})
    if broken == "load":
        vault.save("hubspot", "bad", {"_method": "mcp", "_access_mode": "write", "access_token": "test"})
        load = LocalDataVault.load

        def failing_load(self, engine, name):
            if name == "bad":
                raise RuntimeError(f"decrypt failed token={planted}")
            return load(self, engine, name)

        monkeypatch.setattr(LocalDataVault, "load", failing_load)
    else:
        vault.save("custom_mcp", "bad", {
            "_method": "mcp", "_server_url": "https://mcp.example.com/mcp",
            "_allowed_tools": "[" * 200000, "_access_mode": "write",
        })

    rows = await describe_mcp_tool_context_async(vault, vault.list_connections())

    by_name = {r["name"]: r for r in rows}
    assert by_name["bad"] == {
        "engine": "hubspot" if broken == "load" else "custom_mcp",
        "name": "bad", "tools": [], "est_tokens": 0, "error": "unavailable",
    }
    assert by_name["good"]["error"] is None
    # Two hubspot connections carry their names in tool names; one alone does not.
    prefix = "hubspot__good__" if broken == "load" else "hubspot__"
    assert {t["name"] for t in by_name["good"]["tools"]} == {f"{prefix}{tool}" for tool in ("add", "boom", "search")}
    assert planted not in caplog.text
    assert planted not in json.dumps(rows)


PLANTED = "sk-live-PLANTED-456"


def _corrupt(vault: LocalDataVault, engine: str, name: str, how: str, monkeypatch) -> None:
    """Make one saved record unreadable the way a damaged file or vault does."""
    if how == "bytes":
        vault._path_for(engine, name).write_bytes(b'{"fields": {"_method": "mcp\xff"}}')
    elif how == "list":
        vault._path_for(engine, name).write_text('["mcp"]')
    else:
        read_record = LocalDataVault.read_record

        def failing(self, e, n):
            if (e, n) == (engine, name):
                raise RuntimeError(f"decrypt failed token={PLANTED}")
            return read_record(self, e, n)

        monkeypatch.setattr(LocalDataVault, "read_record", failing)


@pytest.mark.parametrize("how", ["bytes", "list", "raises"])
async def test_an_unreadable_record_reads_unavailable_and_its_peers_keep_their_names(
    tmp_path, sessions, monkeypatch, caplog, how
):
    vault = LocalDataVault(tmp_path)
    for name in ("team", "personal", "bad"):
        vault.save("hubspot", name, {"_method": "mcp", "_access_mode": "write", "access_token": "test"})
    vault.save("slack", "alone", {"_method": "mcp", "_access_mode": "write", "access_token": "test"})
    vault.save("slack", "broken", {"_method": "mcp", "_access_mode": "write", "access_token": "test"})
    connections = vault.list_connections()
    _corrupt(vault, "hubspot", "bad", how, monkeypatch)
    _corrupt(vault, "slack", "broken", "list" if how != "raises" else "bytes", monkeypatch)

    rows = await describe_mcp_tool_context_async(vault, connections)

    by_key = {(r["engine"], r["name"]): r for r in rows}
    for key in (("hubspot", "bad"), ("slack", "broken")):
        assert by_key[key] == {"engine": key[0], "name": key[1], "tools": [], "est_tokens": 0, "error": "unavailable"}
    # Two readable hubspot connections keep the connection in their names; the
    # one readable slack connection lists as it would alone.
    for name in ("team", "personal"):
        assert {t["name"] for t in by_key[("hubspot", name)]["tools"]} == {
            f"hubspot__{name}__{tool}" for tool in ("add", "boom", "search")
        }
    assert {t["name"] for t in by_key[("slack", "alone")]["tools"]} == {f"slack__{t}" for t in ("add", "boom", "search")}
    assert [(r["engine"], r["name"]) for r in rows] == [(c["engine"], c["name"]) for c in connections]
    assert PLANTED not in caplog.text
    assert PLANTED not in json.dumps(rows)
    opened, closed = sessions
    assert len(opened) == len(closed) == 3


@pytest.mark.parametrize("where", ["read_record", "load"])
async def test_a_cancel_raised_for_one_connection_still_cancels_the_call(tmp_path, sessions, monkeypatch, where):
    vault = LocalDataVault(tmp_path)
    for name in ("team", "bad"):
        vault.save("hubspot", name, {"_method": "mcp", "_access_mode": "write", "access_token": "test"})
    real = getattr(LocalDataVault, where)

    def cancelling(self, engine, name):
        if name == "bad":
            raise asyncio.CancelledError
        return real(self, engine, name)

    monkeypatch.setattr(LocalDataVault, where, cancelling)

    with pytest.raises(asyncio.CancelledError):
        await describe_mcp_tool_context_async(vault, vault.list_connections())
    opened, closed = sessions
    assert set(opened) == set(closed)


async def test_a_connection_listed_twice_keeps_its_tools_on_its_first_row(tmp_path, sessions):
    vault = LocalDataVault(tmp_path)
    vault.save("hubspot", "team", {"_method": "mcp", "_access_mode": "write", "access_token": "test"})
    connection = vault.list_connections()[0]

    rows = await describe_mcp_tool_context_async(vault, [connection, dict(connection)])

    assert [r["name"] for r in rows] == ["team", "team"]
    assert {t["name"] for t in rows[0]["tools"]} == {f"hubspot__team__{t}" for t in ("add", "boom", "search")}
    assert rows[1]["tools"] == [] and rows[1]["est_tokens"] == 0
