"""What a scratchpad cell may call through the Code Mode bridge."""

import asyncio
from types import SimpleNamespace

from anton.core.backends.local import LocalScratchpadRuntime
from anton.core.backends.tool_bridge import ToolBridgeServer, arm_tool_bridge, disarm_tool_bridge
from anton.core.backends.user_text import UserText
from anton.core.computer.tool import build_computer_tool
from anton.core.llm.audio import TurnAudioBudget, arm_turn_audio, disarm_turn_audio
from anton.core.llm.images import TurnImageBudget, arm_turn_images, disarm_turn_images
from anton.core.llm.videos import TurnVideoBudget, arm_turn_videos, disarm_turn_videos
from anton.core.tools.registry import ToolRegistry
from anton.core.tools.tool_defs import MEMORIZE_TOOL


async def test_a_cell_cannot_call_run_command(make_session):
    """It runs as a cell itself, so it would wait on the pad that called it."""
    session = make_session()
    session._build_tools()
    bridge = ToolBridgeServer(session)
    assert "run_command" in {t.name for t in session.tool_registry.get_tool_defs()}
    assert "run_command" not in {t["name"] for t in bridge._handle_search("")["tools"]}
    answer = await bridge._handle_call("run_command", {"command": "true"}, parent_tool_call_id=None)
    assert answer["ok"] is False and "top-level tool" in answer["error"]


async def test_a_cell_cannot_drive_the_desktop():
    """Stop ends the cell but not a bridged call, so the desktop tool is called directly only."""
    registry = ToolRegistry()
    registry.register_tool(build_computer_tool("darwin"))
    bridge = ToolBridgeServer(SimpleNamespace(tool_registry=registry))
    assert bridge._handle_search("")["tools"] == []
    answer = await bridge._handle_call("computer", {"action": "observe"}, parent_tool_call_id=None)
    assert answer["ok"] is False and "top-level tool" in answer["error"]


async def test_a_cell_gets_the_bridge_beside_every_other_offer(tmp_path):
    """The pad reads its offer lines in a fixed order; one out of place would run as the cell's code."""
    bridge = ToolBridgeServer(SimpleNamespace(tool_registry=ToolRegistry()))
    await bridge.start()
    armed = [
        (disarm_turn_images, arm_turn_images(TurnImageBudget(
            allowance=lambda: 1, take=lambda: None, record_usage=lambda *_: None))),
        (disarm_turn_videos, arm_turn_videos(TurnVideoBudget(allowance=lambda: (1, 10), take=lambda _: None))),
        (disarm_turn_audio, arm_turn_audio(TurnAudioBudget(allowance=lambda: 1, take=lambda: None))),
        (disarm_tool_bridge, arm_tool_bridge(bridge)),
    ]
    pad = LocalScratchpadRuntime(
        name="offers", coding_provider="openai-compatible", coding_model="stub-model", coding_api_key="k",
        coding_base_url="http://127.0.0.1:9/v1", coding_flavor="minds-passthrough", workspace_path=tmp_path,
        image_model="stub-image", video_model="stub-video", audio_profile={"audio_music_model": "stub-music"},
    )
    await pad.start()
    try:
        items = [item async for item in pad.execute_streaming(
            "print(tools.search())\n"
            "print([n for n in ('generate_image', 'generate_video', 'generate_music') if n in globals()])\n"
            "print_to_user('shown')\n",
            user_text=True,
        )]
    finally:
        await pad.close()
        for disarm, token in reversed(armed):
            disarm(token)
        await bridge.close()
    cell = items[-1]
    assert cell.error is None, cell.error
    assert cell.stdout.splitlines() == ["[]", "['generate_image', 'generate_video', 'generate_music']"]
    assert [item.text for item in items if isinstance(item, UserText)] == ["shown"]
    assert bridge._active_tokens == {}


async def test_a_memory_saved_in_a_cell_is_kept_and_a_refused_one_is_printed(tmp_path):
    """Nothing else tells the model that a memory it did not print was refused."""
    saved, writes = [], []

    async def encode(entries):
        saved.extend((e.text, e.kind, e.scope) for e in entries)

    registry = ToolRegistry()
    registry.register_tool(MEMORIZE_TOOL)
    bridge = ToolBridgeServer(SimpleNamespace(
        tool_registry=registry, _cortex=SimpleNamespace(mode="copilot", encode=encode), _track_memory_write=writes.append,
    ))
    await bridge.start()
    armed = arm_tool_bridge(bridge)
    pad = LocalScratchpadRuntime(
        name="memories", coding_provider="anthropic", coding_model="", coding_api_key="", coding_base_url="",
        workspace_path=tmp_path,
    )
    await pad.start()
    try:
        kept = await pad.execute(
            "_ = tools.memorize('Name is Ana', kind='profile')\n"
            "_ = tools.memorize(text='Amounts in EUR', kind='always')\n"
            "_ = tools.memorize([{'text': 'Short answers', 'kind': 'always', 'scope': 'global'}])\n"
        )
        refused = await pad.execute("_ = tools.memorize('Use tabs', kind='rule')\n")
        partly = await pad.execute(
            "_ = tools.memorize([{'text': 'Use UTC', 'kind': 'always'}, {'text': 'No kind'}])\n"
        )
        await asyncio.gather(*writes)
    finally:
        await pad.close()
        disarm_tool_bridge(armed)
        await bridge.close()
    assert [cell.error for cell in (kept, refused, partly)] == [None] * 3
    assert kept.stdout == ""
    assert "Not saved: 'Use tabs'" in refused.stdout and "Not saved: 'No kind'" in partly.stdout
    assert saved == [
        ("Name is Ana", "profile", "global"), ("Amounts in EUR", "always", "project"),
        ("Short answers", "always", "global"), ("Use UTC", "always", "project"),
    ]
