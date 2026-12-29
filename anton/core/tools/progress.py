"""Progress marker yielded by a streaming tool handler.

Lives in its own leaf module rather than tool_defs.py: tool_defs.py imports
tool_handlers.py at module scope, which pulls in anton.core.backends.base,
anton.core.utils.scratchpad and other heavy dependencies. registry.py imports
ToolDef only under TYPE_CHECKING (a deliberate boundary so the low-level
dispatcher doesn't drag in that chain) but needs ToolProgress at runtime for
isinstance checks — importing it from here keeps that boundary intact.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ToolProgress:
    """`kind` says how the text is shown: a `"step"` line is printed once and
    stays; a `"peek"` is the live tail of what the tool is producing right
    now and replaces the previous peek in the transient footer (relayed as
    the `tool_peek` phase); a `"message"` is markdown written for the user,
    shown as an agent message (relayed as `StreamToolResult(action="message")`
    to a host that declared `tool_messages`); a `"status"` is a code for what
    the tool waits for now, empty to clear, never kept (relayed as the
    `tool_status` phase). See `ToolRegistry.dispatch_tool`."""

    text: str
    kind: str = "step"


def renders_tool_messages(session) -> bool:
    """Whether a `"message"` marker reaches the user on this session.

    The one gate for both sides: the registry relays a message only when this
    holds, and a tool reports the message as shown only when it does.
    """
    return (
        bool(getattr(session, "tool_messages", False))
        and getattr(session, "emitter", None) is not None
    )
