import asyncio
import json

import pytest
from mcp_types import ToolAnnotations

from anton.core.datasources.data_vault import LocalDataVault
from anton.core.mcp import wiring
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
        "engine": by_name["bad"]["engine"], "name": "bad", "tools": [], "est_tokens": 0, "error": "unavailable",
    }
    assert by_name["good"]["error"] is None
    # Two hubspot connections carry their names in tool names; one alone does not.
    prefix = "hubspot__good__" if broken == "load" else "hubspot__"
    assert {t["name"] for t in by_name["good"]["tools"]} == {f"{prefix}{tool}" for tool in ("add", "boom", "search")}
    assert planted not in caplog.text
    assert planted not in json.dumps(rows)
