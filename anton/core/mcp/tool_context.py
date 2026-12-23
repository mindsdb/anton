"""Describe the MCP tool definitions a turn would send, grouped by connection."""

from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter
from typing import TYPE_CHECKING, Literal, TypedDict

from anton.core.mcp.wiring import _discover_one, _mcp_discovery_targets, close_mcp_sessions
from anton.core.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from anton.core.datasources.data_vault import DataVault
    from anton.core.tools.tool_defs import ToolDef

logger = logging.getLogger(__name__)

#: Seconds one connection may take to open its session and list its tools.
#: The close after it keeps the HTTP client's own timeout; the turn has no such limit.
TOOL_CONTEXT_TIMEOUT_SECONDS = 10.0


class ToolContext(TypedDict):
    """One tool as a turn sends it: its registered name, its description and
    the estimated tokens of its whole definition (name, description, input
    schema)."""

    name: str
    description: str
    est_tokens: int


class ConnectionToolContext(TypedDict):
    """One connection's tools in turn order and their summed estimate.

    ``error`` is ``"unavailable"`` when the connection's record could not be
    read or its server could not be listed; ``tools`` is then empty.
    """

    engine: str
    name: str
    tools: list[ToolContext]
    est_tokens: int
    error: Literal["unavailable"] | None


def estimate_tool_tokens(definition: dict) -> int:
    """Estimate the size of a dumped tool definition at about three characters per token."""
    return len(json.dumps(definition, ensure_ascii=False)) // 3 + 1


def _log_failure(engine: str, name: str, exc: Exception) -> None:
    """Log a connection's failure by type only: its message may carry a value from the record."""
    logger.warning("tool context: listing failed for %s/%s (%s)", engine, name, type(exc).__name__)


def _guarded_targets(vault: DataVault, connections: list[dict[str, str]]) -> list[tuple[str, str, bool | None]]:
    """The turn's discovery targets, ``(engine, name, disambiguate)`` in input
    order, checked one connection at a time.

    A connection whose record cannot be read while checking whether it is an
    MCP connection gets ``None`` in place of ``disambiguate`` and is left out
    of the per-engine count; a turn would fail on it instead.
    """
    found: list[tuple[str, str, bool]] = []
    for connection in connections:
        try:
            targets = _mcp_discovery_targets(vault, [connection])
        except Exception as exc:
            _log_failure(connection["engine"], connection["name"], exc)
            found.append((connection["engine"], connection["name"], False))
            continue
        found.extend((engine, name, True) for engine, name, _ in targets)
    engine_counts = Counter(engine for engine, _, readable in found if readable)
    return [
        (engine, name, engine_counts[engine] > 1 if readable else None) for engine, name, readable in found
    ]


async def _list_and_close(
    vault: DataVault, engine: str, name: str, disambiguate: bool | None
) -> list[ToolDef] | None:
    """Return definitions or None on failure, closing the session in its opening task.

    A failure before a session opens, such as a record that will not load,
    is this connection's alone: it reads as unavailable and its peers still
    list. So does a server that has not opened and listed its tools within
    TOOL_CONTEXT_TIMEOUT_SECONDS; its session is closed on the way out.
    ``disambiguate`` is None for a record that could not be read.
    """
    if disambiguate is None:
        return None
    try:
        async with asyncio.timeout(TOOL_CONTEXT_TIMEOUT_SECONDS):
            tools, session = await _discover_one(vault, engine, name, disambiguate=disambiguate)
    except Exception as exc:
        _log_failure(engine, name, exc)
        return None
    if session is None:
        return None
    # Only the turn needs live handlers. Release this session before waiting for slower peers.
    await close_mcp_sessions([session])
    return tools


async def describe_mcp_tool_context_async(
    vault: DataVault, connections: list[dict[str, str]]
) -> list[ConnectionToolContext]:
    """List model-facing MCP tools and estimated sizes in turn registration order.

    Opens one MCP session per MCP connection and closes it before returning.
    A connection that fails, from an unreadable record to a server that does
    not answer within TOOL_CONTEXT_TIMEOUT_SECONDS, reads ``error:
    "unavailable"`` with no tools; its peers still list. Cancellation
    propagates.
    """
    targets = _guarded_targets(vault, connections)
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
