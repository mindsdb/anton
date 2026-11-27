"""Describe the MCP tool definitions a turn would send, grouped by connection."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import TYPE_CHECKING, Literal, TypedDict

from anton.core.mcp.wiring import _discover_one, _mcp_discovery_targets, close_mcp_sessions
from anton.core.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from anton.core.datasources.data_vault import DataVault
    from anton.core.tools.tool_defs import ToolDef

logger = logging.getLogger(__name__)


class ToolContext(TypedDict):
    name: str
    description: str
    est_tokens: int


class ConnectionToolContext(TypedDict):
    engine: str
    name: str
    tools: list[ToolContext]
    est_tokens: int
    error: Literal["unavailable"] | None


def estimate_tool_tokens(definition: dict) -> int:
    """Estimate the size of a dumped tool definition at about three characters per token."""
    return len(json.dumps(definition, ensure_ascii=False)) // 3 + 1


async def _list_and_close(vault: DataVault, engine: str, name: str, disambiguate: bool) -> list[ToolDef] | None:
    """Return definitions or None on discovery failure, closing the session in its opening task.

    A failure before a session opens, such as a record that will not load,
    is this connection's alone: it reads as unavailable and its peers still
    list. Only the error's type is logged, since its message may carry a value
    from the record.
    """
    try:
        tools, session = await _discover_one(vault, engine, name, disambiguate=disambiguate)
    except Exception as exc:
        logger.warning("tool context: listing failed for %s/%s (%s)", engine, name, type(exc).__name__)
        return None
    if session is None:
        return None
    # Only the turn needs live handlers. Release this session before waiting for slower peers.
    await close_mcp_sessions([session])
    return tools


async def describe_mcp_tool_context_async(
    vault: DataVault, connections: list[dict[str, str]]
) -> list[ConnectionToolContext]:
    """List model-facing MCP tools and estimated sizes in turn registration order."""
    targets = _mcp_discovery_targets(vault, connections)
    async with asyncio.TaskGroup() as group:
        listings = [group.create_task(_list_and_close(vault, *target)) for target in targets]

    registry = ToolRegistry()
    owners: dict[str, ConnectionToolContext] = {}
    rows: list[ConnectionToolContext] = []
    for (engine, name, _), listing in zip(targets, listings, strict=True):
        tools = listing.result()
        row: ConnectionToolContext = {
            "engine": engine, "name": name, "tools": [], "est_tokens": 0,
            "error": "unavailable" if tools is None else None,
        }
        rows.append(row)
        for tool in tools or ():
            registry.register_tool(tool)
            # The turn registry keeps the first definition with a given name.
            owners.setdefault(tool.name, row)

    for definition in registry.dump():
        owner = owners[definition["name"]]
        size = estimate_tool_tokens(definition)
        owner["tools"].append({
            "name": definition["name"], "description": definition["description"], "est_tokens": size,
        })
        owner["est_tokens"] += size
    return rows
