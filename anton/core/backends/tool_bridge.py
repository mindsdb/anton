"""Loopback host-tool RPC bridge for Code Mode inside local scratchpad cells.

Exposes a per-session ``127.0.0.1`` ephemeral-port HTTP/JSON server on the
session's own asyncio event loop. Each scratchpad cell receives a fresh random
bearer token via ``CELL_TOOL_BRIDGE_MARKER`` and invokes host-registered tools
through the pre-injected ``tools`` namespace proxy (``tools.search``,
``tools.describe``, ``tools.call``, ``tools.recall_skill``, ``tools.read_file``,
``tools.memorize``, ``tools.list_artifacts``, ``tools.create_artifact``,
``tools.update_artifact``, ``tools.inspect_artifact``, ``tools.create_skill_draft``).

Every RPC dispatches through ``session.tool_registry.dispatch_tool(...)`` on the
host, preserving host auth, sandbox read policies, write-approval checks,
artifact/memory tracking, deferred tool unlocks, credential scrubbing, and
telemetry. Because ``LocalScratchpadRuntime._read_result`` awaits subprocess
stdout on the same event loop while cell code waits for the HTTP response, the
loopback call completes without thread-crossing or pipe deadlocks.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import os
import secrets
import time
from contextvars import ContextVar, Token
from typing import TYPE_CHECKING, Any

from anton.utils.datasources import scrub_credentials

if TYPE_CHECKING:
    from anton.core.session import ChatSession
    from anton.core.tools.tool_defs import ToolDef

logger = logging.getLogger(__name__)

# Opt-out environment switch; Code Mode is on by default for local scratchpads.
CODE_MODE_ENV = "ANTON_CODE_MODE"

# Tools that MUST stay top-level and are never callable through the scratchpad
# RPC bridge (prevents recursive scratchpad deadlocks, keeps multimodal vision
# blocks top-level, and keeps user-eliciting / sub-pipeline tools top-level).
BRIDGE_FORBIDDEN_TOOLS: frozenset[str] = frozenset({
    "scratchpad",
    "computer",  # Stop does not cancel a bridged call, and its screenshots would be dropped
    "run_command",  # runs as a cell, so it would wait on the pad that called it
    "generate_artifact",
    "edit_artifact",
    "ask_user",
    "select_path",
    "approve_held_write",
    "read_image",
    "generate_image",
    "connect_new_datasource",
})

# Secondary non-interactive tools folded out of top-level LLM tool schemas when
# Code Mode is active. They remain registered in ``session.tool_registry`` so
# the host RPC bridge dispatches them with full host invariants intact.
CODE_MODE_FOLDED_TOOLS: frozenset[str] = frozenset({
    "read_text_file",
    "memorize",
    "list_artifacts",
    "create_artifact",
    "update_artifact",
    "inspect_artifact",
    "create_skill_draft",
    "recall_skill",
    "recall",
    "list_docs",
    "list_scheduled_tasks",
    "manage_scheduled_task",
    "recall_history",
    "launch_backend",
})

_MAX_HEADER_BYTES = 64 * 1024
_MAX_BODY_BYTES = 16 * 1024 * 1024

_current_bridge: ContextVar["ToolBridgeServer | None"] = ContextVar(
    "anton_tool_bridge", default=None
)
_in_bridge_call: ContextVar[bool] = ContextVar(
    "anton_in_tool_bridge_call", default=False
)


def code_mode_env_enabled() -> bool:
    """Whether ``ANTON_CODE_MODE`` allows Code Mode (default True)."""
    raw = os.environ.get(CODE_MODE_ENV, "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def is_code_mode_folded(tool: "ToolDef") -> bool:
    """Whether ``tool`` is folded into Code Mode (hidden from top-level schemas)."""
    if tool.name in BRIDGE_FORBIDDEN_TOOLS:
        return False
    if tool.name in CODE_MODE_FOLDED_TOOLS:
        return True
    # Non-interactive host publish_or_preview folds cleanly; CLI interactive
    # prompt mode stays top-level.
    if tool.name == "publish_or_preview":
        desc = getattr(tool, "description", "") or ""
        return "prompts the user to preview/publish/skip" not in desc
    return False


def current_tool_bridge() -> "ToolBridgeServer | None":
    """Return the active session's loopback tool bridge, or None."""
    return _current_bridge.get()


def arm_tool_bridge(bridge: "ToolBridgeServer | None") -> Token["ToolBridgeServer | None"]:
    """Bind ``bridge`` in the current asyncio context; pair with ``disarm_tool_bridge``."""
    return _current_bridge.set(bridge)


def disarm_tool_bridge(token: Token["ToolBridgeServer | None"]) -> None:
    """Restore the previous tool bridge binding."""
    _current_bridge.reset(token)


def in_code_mode_bridge() -> bool:
    """True while a host tool handler is executing on behalf of a Code Mode RPC."""
    return _in_bridge_call.get()


def _first_sentence(text: str, limit: int = 160) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1].rstrip() + "…"


def _stringify_content(content: Any) -> str:
    """Convert a ToolOutcome content payload (str or multimodal block list) to text."""
    if isinstance(content, str):
        return scrub_credentials(content)
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text" and isinstance(block.get("text"), str):
                    parts.append(scrub_credentials(block["text"]))
                elif block.get("type") == "image":
                    parts.append("[image block omitted in scratchpad text bridge]")
            elif isinstance(block, str):
                parts.append(scrub_credentials(block))
        return "\n".join(parts)
    return scrub_credentials(str(content))


def _http_response(status: int, reason: str, payload: dict[str, Any]) -> bytes:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = (
        f"HTTP/1.1 {status} {reason}\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        f"Content-Length: {len(body)}\r\n"
        "Connection: close\r\n"
        "\r\n"
    ).encode("ascii")
    return headers + body


class ToolBridgeServer:
    """Per-session loopback HTTP/JSON bridge dispatching host tools for scratchpad cells."""

    def __init__(self, session: "ChatSession") -> None:
        self._session = session
        self._server: asyncio.AbstractServer | None = None
        self._url: str = ""
        # Active per-cell bearer tokens -> originating scratchpad tool_call_id (if any).
        self._active_tokens: dict[str, str | None] = {}

    @property
    def url(self) -> str:
        return self._url

    @property
    def running(self) -> bool:
        return self._server is not None and self._server.is_serving()

    async def start(self) -> None:
        if self.running:
            return
        self._server = await asyncio.start_server(
            self._handle_client,
            host="127.0.0.1",
            port=0,
            limit=_MAX_HEADER_BYTES,
        )
        sockets = self._server.sockets
        if not sockets:
            await self.close()
            raise RuntimeError("ToolBridgeServer failed to bind a loopback socket")
        port = sockets[0].getsockname()[1]
        self._url = f"http://127.0.0.1:{port}/rpc"

    def close_nowait(self) -> None:
        """Synchronously revoke active tokens and close the listening socket."""
        self._active_tokens.clear()
        server, self._server = self._server, None
        self._url = ""
        if server is not None:
            with contextlib.suppress(Exception):
                server.close()

    async def close(self) -> None:
        self._active_tokens.clear()
        server, self._server = self._server, None
        self._url = ""
        if server is not None:
            server.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(server.wait_closed(), timeout=2.0)

    def activate_cell(self, parent_tool_call_id: str | None = None) -> str:
        """Mint and activate a per-cell bearer token."""
        token = secrets.token_hex(16)
        self._active_tokens[token] = parent_tool_call_id
        return token

    def deactivate_cell(self, token: str) -> None:
        """Revoke a per-cell bearer token once the cell completes or is killed."""
        self._active_tokens.pop(token, None)

    def _authenticate(self, auth_header: str) -> tuple[bool, str | None]:
        prefix = "Bearer "
        if not auth_header.startswith(prefix):
            return False, None
        supplied = auth_header[len(prefix):].strip()
        if not supplied:
            return False, None
        for active_token, parent_id in list(self._active_tokens.items()):
            if hmac.compare_digest(supplied, active_token):
                return True, parent_id
        return False, None

    def _bridgeable_tools(self) -> list["ToolDef"]:
        return [
            t
            for t in self._session.tool_registry.get_tool_defs()
            if t.name not in BRIDGE_FORBIDDEN_TOOLS
        ]

    def _handle_search(self, query: str) -> dict[str, Any]:
        q_tokens = [tok for tok in query.lower().split() if tok]
        results: list[dict[str, Any]] = []
        for tool in self._bridgeable_tools():
            schema = tool.input_schema or {}
            props = schema.get("properties") or {}
            req = list(schema.get("required") or [])
            haystack = " ".join([
                tool.name,
                tool.description or "",
                " ".join(props.keys()),
            ]).lower()
            if q_tokens and not all(tok in haystack for tok in q_tokens):
                # Soft fallback: keep if any token hits name or description
                if not any(tok in haystack for tok in q_tokens):
                    continue
            results.append({
                "name": tool.name,
                "summary": _first_sentence(tool.description or ""),
                "params": list(props.keys()),
                "required": req,
            })
        return {"ok": True, "tools": results}

    def _handle_describe(self, name: str) -> dict[str, Any]:
        target = next((t for t in self._bridgeable_tools() if t.name == name), None)
        if target is None:
            if name in BRIDGE_FORBIDDEN_TOOLS:
                return {
                    "ok": False,
                    "error": f"Tool '{name}' is a top-level tool and cannot be called via tools.* inside scratchpad.",
                }
            avail = ", ".join(t.name for t in self._bridgeable_tools())
            return {
                "ok": False,
                "error": f"Tool '{name}' is not available via tools.*. Available: {avail}",
            }
        info: dict[str, Any] = {
            "name": target.name,
            "description": target.description,
            "input_schema": target.input_schema,
        }
        if target.prompt:
            info["prompt"] = target.prompt
        return {"ok": True, "tool": info}

    async def _handle_call(
        self, name: str, arguments: dict[str, Any], *, parent_tool_call_id: str | None
    ) -> dict[str, Any]:
        if name in BRIDGE_FORBIDDEN_TOOLS:
            return {
                "ok": False,
                "error": f"Tool '{name}' is a top-level tool and cannot be invoked inside scratchpad.",
            }
        available = {t.name for t in self._bridgeable_tools()}
        if name not in available:
            avail_str = ", ".join(sorted(available))
            return {
                "ok": False,
                "error": f"Tool '{name}' is not registered for Code Mode. Available: {avail_str}",
            }

        args = dict(arguments) if isinstance(arguments, dict) else {}
        if name == "recall_skill":
            # In Code Mode, returned skills live in scratchpad Python RAM rather
            # than LLM chat history. When neither `query` nor `full` is given,
            # default to full=True so large schemas load completely in one call.
            if not args.get("query") and "full" not in args:
                args["full"] = True

        t0 = time.monotonic()
        bridge_tok = _in_bridge_call.set(True)
        try:
            outcome = await self._session.tool_registry.dispatch_tool(
                self._session,
                name,
                args,
                tool_call_id=parent_tool_call_id,
            )
            elapsed_ms = max((time.monotonic() - t0) * 1000.0, 0.0)
            content = _stringify_content(outcome.content)
            recorder = getattr(self._session, "_record_code_mode_call", None)
            if callable(recorder):
                recorder(
                    name=name,
                    ok=outcome.ok,
                    duration_ms=elapsed_ms,
                    reason=outcome.reason or "",
                    arguments=args,
                )
            return {
                "ok": outcome.ok is not False,
                "content": content,
                "reason": outcome.reason or "",
            }
        except Exception as exc:
            elapsed_ms = max((time.monotonic() - t0) * 1000.0, 0.0)
            recorder = getattr(self._session, "_record_code_mode_call", None)
            if callable(recorder):
                recorder(
                    name=name,
                    ok=False,
                    duration_ms=elapsed_ms,
                    reason=type(exc).__name__,
                    arguments=args,
                    error_type=type(exc).__name__,
                )
            logger.warning("Code Mode bridge call %s raised: %s", name, exc, exc_info=True)
            return {
                "ok": False,
                "error": f"Tool '{name}' failed: {exc}",
                "content": f"Tool '{name}' failed: {exc}",
                "reason": type(exc).__name__,
            }
        finally:
            _in_bridge_call.reset(bridge_tok)

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            try:
                header_bytes = await asyncio.wait_for(
                    reader.readuntil(b"\r\n\r\n"), timeout=10.0
                )
            except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError):
                writer.write(_http_response(400, "Bad Request", {"ok": False, "error": "Malformed HTTP headers"}))
                await writer.drain()
                return

            header_text = header_bytes.decode("latin-1", errors="replace")
            lines = header_text.split("\r\n")
            if not lines:
                writer.write(_http_response(400, "Bad Request", {"ok": False, "error": "Empty request"}))
                await writer.drain()
                return

            parts = lines[0].split(" ")
            if len(parts) < 2 or parts[0] != "POST" or parts[1] != "/rpc":
                writer.write(_http_response(404, "Not Found", {"ok": False, "error": "Expected POST /rpc"}))
                await writer.drain()
                return

            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            authed, parent_tool_call_id = self._authenticate(headers.get("authorization", ""))
            if not authed:
                writer.write(_http_response(401, "Unauthorized", {"ok": False, "error": "Invalid or expired bridge token"}))
                await writer.drain()
                return

            try:
                content_length = int(headers.get("content-length", "0"))
            except ValueError:
                writer.write(_http_response(400, "Bad Request", {"ok": False, "error": "Invalid Content-Length"}))
                await writer.drain()
                return

            if content_length < 0 or content_length > _MAX_BODY_BYTES:
                writer.write(_http_response(413, "Payload Too Large", {"ok": False, "error": "RPC payload too large"}))
                await writer.drain()
                return

            try:
                raw_body = await asyncio.wait_for(
                    reader.readexactly(content_length), timeout=15.0
                ) if content_length else b"{}"
            except (asyncio.IncompleteReadError, asyncio.TimeoutError):
                writer.write(_http_response(400, "Bad Request", {"ok": False, "error": "Incomplete RPC body"}))
                await writer.drain()
                return

            try:
                req = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                writer.write(_http_response(400, "Bad Request", {"ok": False, "error": f"Invalid JSON: {exc}"}))
                await writer.drain()
                return

            if not isinstance(req, dict):
                writer.write(_http_response(400, "Bad Request", {"ok": False, "error": "RPC payload must be a JSON object"}))
                await writer.drain()
                return

            op = str(req.get("op") or "").strip()
            if op == "search":
                resp_payload = self._handle_search(str(req.get("query") or ""))
            elif op == "describe":
                resp_payload = self._handle_describe(str(req.get("name") or "").strip())
            elif op == "call":
                name = str(req.get("name") or "").strip()
                arguments = req.get("arguments")
                if arguments is None:
                    arguments = {}
                if not isinstance(arguments, dict):
                    resp_payload = {"ok": False, "error": "`arguments` must be a JSON object"}
                else:
                    resp_payload = await self._handle_call(
                        name, arguments, parent_tool_call_id=parent_tool_call_id
                    )
            else:
                resp_payload = {"ok": False, "error": f"Unknown RPC op: {op!r}"}

            writer.write(_http_response(200, "OK", resp_payload))
            await writer.drain()
        except Exception as exc:
            logger.debug("ToolBridgeServer client error: %s", exc, exc_info=True)
            with contextlib.suppress(Exception):
                writer.write(_http_response(500, "Internal Server Error", {"ok": False, "error": str(exc)}))
                await writer.drain()
        finally:
            with contextlib.suppress(Exception):
                writer.close()
                await writer.wait_closed()


__all__ = [
    "BRIDGE_FORBIDDEN_TOOLS",
    "CODE_MODE_ENV",
    "CODE_MODE_FOLDED_TOOLS",
    "ToolBridgeServer",
    "arm_tool_bridge",
    "code_mode_env_enabled",
    "current_tool_bridge",
    "disarm_tool_bridge",
    "in_code_mode_bridge",
    "is_code_mode_folded",
]
