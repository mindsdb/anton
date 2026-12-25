"""A turn whose cell calls print_to_user(): what the host shows and what the model reads.

The turns run a fake model over a real local scratchpad.
"""
from __future__ import annotations

import json
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from anton.chat_session import get_runtime_factory
from anton.config.settings import AntonSettings
from anton.core.backends.remote import remote_scratchpad_runtime_factory
from anton.core.backends.user_text import UserText
from anton.core.llm.provider import LLMResponse, StreamComplete, StreamToolResult, ToolCall, Usage
from anton.core.session import ChatSession, ChatSessionConfig, _VerifierVerdict
from tests.conftest import make_mock_llm

_DEFAULTS = dict(coding_provider="anthropic", coding_model="", coding_api_key="", coding_base_url="")


async def _turn(tmp_path, code: str, *, streaming: bool = True, stop: bool = False, **config) -> SimpleNamespace:
    """A turn whose model runs `code` in a real pad, then answers. `stop` presses Stop on the cell's second text."""
    workspace = MagicMock(base=tmp_path)
    workspace.artifacts_dir = tmp_path / "artifacts"
    workspace.build_anton_md_context.return_value = ""
    llm = make_mock_llm()
    llm.generate_object_code = AsyncMock(return_value=_VerifierVerdict(status="COMPLETE", reason="done"))
    requests: list[dict] = []

    def plan_stream(**kwargs):
        requests.append({"system": str(kwargs.get("system")), "tools": kwargs.get("tools"),
                         "messages": json.dumps(kwargs.get("messages"), default=str)})
        usage = Usage(input_tokens=1, output_tokens=1)
        call = ToolCall(id="tc_cell", name="scratchpad", input={"action": "exec", "name": "main", "code": code})
        response = (
            LLMResponse(content="running", tool_calls=[call], usage=usage, stop_reason="tool_use")
            if len(requests) == 1
            else LLMResponse(content="The tree is above.", tool_calls=[], usage=usage, stop_reason="end_turn")
        )

        async def gen():
            yield StreamComplete(response=response)

        return gen()

    llm.plan_stream = plan_stream
    session = ChatSession(ChatSessionConfig(llm_client=llm, workspace=workspace, **config))
    pad = get_runtime_factory(SimpleNamespace(backend="local"))(
        name="main", cells=None, workspace_path=tmp_path, **_DEFAULTS
    )
    await pad.start()
    if stop:
        run = pad.execute_streaming

        async def stopped(*args, **kwargs):
            texts = 0
            async for item in run(*args, **kwargs):
                texts += isinstance(item, UserText)
                if texts == 2:
                    session._cancel_event.set()
                yield item

        pad.execute_streaming = stopped
    session._scratchpads.get_or_create = AsyncMock(return_value=pad)
    events = []
    try:
        with patch("anton.analytics.send_event"):
            if streaming:
                events = [event async for event in session.turn_stream("give me dir tree")]
            else:
                await session.turn("give me dir tree")
    finally:
        await pad.close()
        await session.close()
    results = [event for event in events if isinstance(event, StreamToolResult)]
    return SimpleNamespace(requests=requests, results=results, offers=session.offers_user_text)


_SHOW = "print_to_user('a/\\nb/')\nprint_to_user('**x**', format='md')"


async def test_a_turn_shows_each_text_after_the_cells_result(tmp_path):
    turn = await _turn(tmp_path, _SHOW, tool_messages=True)
    assert [(event.name, event.action, event.id) for event in turn.results] == [
        ("scratchpad", "exec", "tc_cell"),
        ("print_to_user", "message", "tc_cell"),
        ("print_to_user", "message", "tc_cell"),
    ]
    assert [event.content for event in turn.results[1:]] == ["```text\na/\nb/\n```", "**x**"]
    assert "a/" not in json.loads(turn.results[0].content)["stdout"]
    assert "[shown to user]" in turn.requests[1]["messages"]
    assert "print_to_user(text" in turn.requests[0]["system"]
    pad_tool = next(tool for tool in turn.requests[0]["tools"] if tool["name"] == "scratchpad")
    assert "print_to_user(text, format)" in pad_tool["description"]


async def test_a_loop_makes_one_message(tmp_path):
    turn = await _turn(tmp_path, "for d in ('a/', 'b/', 'c/'):\n    print_to_user(d)", tool_messages=True)
    assert [event.content for event in turn.results[1:]] == ["```text\na/\nb/\nc/\n```"]
    assert "3 lines, 8 characters" in turn.requests[1]["messages"]


async def test_a_call_past_the_limit_makes_no_empty_message(tmp_path):
    turn = await _turn(tmp_path, "print_to_user('a' * 50_000)\nprint_to_user('**x**', format='md')", tool_messages=True)
    assert len(turn.results) == 2
    assert "It was cut" in turn.requests[1]["messages"]


async def test_the_lean_prompt_offers_the_helper(tmp_path):
    settings = AntonSettings(_env_file=None, lean_prompt=True)
    turn = await _turn(tmp_path, _SHOW, tool_messages=True, settings=settings)
    pad_tool = next(tool for tool in turn.requests[0]["tools"] if tool["name"] == "scratchpad")
    assert pad_tool["description"].startswith("Persistent Python scratchpad")
    assert "print_to_user(text, format)" in pad_tool["description"]
    assert "print_to_user(text" in turn.requests[0]["system"]


def test_a_session_on_the_remote_backend_does_not_offer_the_helper():
    factory = partial(remote_scratchpad_runtime_factory, endpoint_url="https://x", api_key="k")
    session = ChatSession(ChatSessionConfig(llm_client=make_mock_llm(), tool_messages=True, runtime_factory=factory))
    assert session.offers_user_text is False


async def test_a_failed_cells_texts_are_shown(tmp_path):
    turn = await _turn(tmp_path, "print_to_user('a/')\n1 / 0", tool_messages=True)
    assert turn.results[-1].name == "print_to_user"
    assert "leave out this call unless the text changes" in turn.requests[1]["messages"]


async def test_a_stopped_turn_shows_nothing(tmp_path):
    turn = await _turn(tmp_path, "print_to_user('a/')\nprint_to_user('b/')\nimport time\ntime.sleep(5)", tool_messages=True, stop=True)
    assert [event for event in turn.results if event.name == "print_to_user"] == []


@pytest.mark.parametrize("config", [{}, {"tool_messages": True, "scheduled_run": True}])
async def test_where_text_cannot_be_shown_it_is_printed_and_not_offered(tmp_path, config):
    turn = await _turn(tmp_path, _SHOW, **config)
    assert not turn.offers
    assert [event.name for event in turn.results] == ["scratchpad"]
    assert "The user can't see this" in turn.requests[1]["messages"]
    assert "print_to_user" not in turn.requests[0]["system"]
    assert "print_to_user" not in json.dumps(turn.requests[0]["tools"])


async def test_turn_without_streaming_prints_the_text(tmp_path):
    turn = await _turn(tmp_path, _SHOW, streaming=False, tool_messages=True)
    assert "The user can't see this" in turn.requests[1]["messages"]
    assert "[shown to user]" not in turn.requests[1]["messages"]
