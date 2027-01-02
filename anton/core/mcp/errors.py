"""Permanent vs. transient MCP failure classification.

Mirrors the same split the OAuth token-refresh path already makes for a dead
grant vs. a network blip (see ``auth/datavault/services.py``'s
``get_valid_access_token``): a permanent failure means the stored credential
itself is no good and only "reconnect {engine}" fixes it; a transient one
(rate limit, transport hiccup, a mid-turn session death) gets one silent
retry with the same stored token before anything reaches the user — never a
confusing raw error, and never confused for a broken connection when it
wasn't.
"""

from __future__ import annotations

import httpx2
import mcp


class McpError(Exception):
    """Base for the classified MCP failure kinds."""


class McpTransientError(McpError):
    """A rate limit or transport hiccup — worth one retry with a fresh call."""


class McpOutcomeUnknown(McpError):
    """A call that may change something got no answer, or an error for one, so
    the server may have run it. Not a transient error: it is never repeated, and
    the caller says so. `answered` is the error the server sent, "" for none."""

    def __init__(self, message: str, *, answered: str = "") -> None:
        super().__init__(message)
        self.answered = answered


class McpPermanentError(McpError):
    """A rejected or expired credential — surface as "reconnect {engine}", never retried."""


class McpTokenRejected(McpPermanentError):
    """The MCP server answered 401 or 403: the token is expired, revoked or
    not allowed (for example, a workspace admin hasn't approved the app)."""

    def __init__(self, status_code: int, message: str = "") -> None:
        super().__init__(message or f"MCP server rejected the token (HTTP {status_code})")
        self.status_code = status_code


class McpEgressBlocked(McpPermanentError):
    """A custom MCP server's URL or address is not one anton will connect to.

    Permanent: retrying the same URL resolves to the same refusal.
    """


class McpHostUnresolved(McpTransientError):
    """A custom MCP server's host name did not resolve.

    Transient, and not an `McpEgressBlocked`: lookups fail for a moment too,
    so a caller must never show one as an address that is not allowed.
    """


#: HTTP status codes that mean the credential itself was rejected, not that
#: something transient went wrong in transit. OAuth Bearer auth is checked
#: at the HTTP transport layer (before a request ever reaches JSON-RPC
#: method dispatch), so this is where an auth failure actually surfaces —
#: see the `mcp.MCPError` branch below for why its own error codes can
#: never carry this signal.
_AUTH_FAILURE_STATUS_CODES = frozenset({401, 403})


def classify_mcp_error(exc: Exception) -> McpError:
    """Classify `exc` as `McpPermanentError` or `McpTransientError`.

    Idempotent: an exception that's already an `McpError` is returned
    as-is. Everything else defaults to transient — an exception type this
    function doesn't recognize (a new httpx2 error, a library upgrade
    changing a type) is far more likely to be a transport blip than a
    credential problem, and the fail-open direction here is safe: a
    genuinely dead credential just needs one extra retry (which will fail
    the same way) before the caller's own final-attempt handling surfaces
    "reconnect" anyway — see `McpSession.call_tool`.
    """
    if isinstance(exc, McpError):
        return exc
    if isinstance(exc, httpx2.HTTPStatusError) and exc.response.status_code in _AUTH_FAILURE_STATUS_CODES:
        return McpTokenRejected(exc.response.status_code, str(exc))
    if isinstance(exc, mcp.MCPError):
        # `mcp.MCPError.code` is a JSON-RPC error code — the SDK's own
        # reserved range is -32000..-32700 (PARSE_ERROR, INVALID_PARAMS,
        # CONNECTION_CLOSED, ...), never an HTTP status like 401/403, and
        # this protocol has no error code of its own for "the credential
        # was rejected" — that's an HTTP-layer concern, handled by the
        # branch above. So every MCPError is transient: it's a protocol-
        # level failure (malformed request, method not found, connection
        # closed mid-call), not evidence the stored token is dead.
        return McpTransientError(str(exc))
    return McpTransientError(str(exc))
