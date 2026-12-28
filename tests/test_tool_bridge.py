"""What a scratchpad cell may call through the Code Mode bridge."""

from anton.core.backends.tool_bridge import ToolBridgeServer


async def test_a_cell_cannot_call_run_command(make_session):
    """It runs as a cell itself, so it would wait on the pad that called it."""
    session = make_session()
    session._build_tools()
    bridge = ToolBridgeServer(session)
    assert "run_command" in {t.name for t in session.tool_registry.get_tool_defs()}
    assert "run_command" not in {t["name"] for t in bridge._handle_search("")["tools"]}
    answer = await bridge._handle_call("run_command", {"command": "true"}, parent_tool_call_id=None)
    assert answer["ok"] is False and "top-level tool" in answer["error"]
