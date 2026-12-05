from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import openai as oai_mod
import pytest

from anton.core.llm import openai as anton_oai
from anton.core.llm.openai import OpenAIProvider, _with_claude_cache_breakpoints
from anton.core.llm.prompt_builder import SESSION_CONTEXT_MARKER

EPHEMERAL = {"type": "ephemeral"}
SYSTEM = "shared rules" + SESSION_CONTEXT_MARKER + "this project"


def test_claude_splits_the_system_prompt_and_marks_the_latest_message():
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "result"},
    ]

    out = _with_claude_cache_breakpoints(messages, "sonnet-5-5")

    assert out[0]["content"] == [
        {"type": "text", "text": "shared rules", "cache_control": EPHEMERAL},
        {"type": "text", "text": SESSION_CONTEXT_MARKER + "this project", "cache_control": EPHEMERAL},
    ]
    assert out[-1]["cache_control"] == EPHEMERAL
    # Where the previous request ended: just before the latest assistant turn.
    assert out[1]["content"] == [{"type": "text", "text": "hi", "cache_control": EPHEMERAL}]
    assert out[2] == messages[2]
    assert messages[0]["content"] == SYSTEM


def test_a_user_message_is_marked_on_its_text():
    out = _with_claude_cache_breakpoints(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "hi"}], "claude-sonnet-5-5")

    assert out[-1]["content"] == [{"type": "text", "text": "hi", "cache_control": EPHEMERAL}]


def test_other_models_are_left_alone():
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "hi"}]

    assert _with_claude_cache_breakpoints(messages, "gpt-luna-6") is messages


def test_the_previous_request_end_and_the_last_text_part_are_marked():
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "draw it"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "saved"},
        {"role": "user", "content": [{"type": "text", "text": "screenshot"}, image]},
    ]

    out = _with_claude_cache_breakpoints(messages, "sonnet-5-5")

    assert out[1]["content"][0]["cache_control"] == EPHEMERAL
    assert out[-1]["content"] == [{"type": "text", "text": "screenshot", "cache_control": EPHEMERAL}, image]
    assert "cache_control" not in out[3]


def test_empty_text_is_never_marked():
    out = _with_claude_cache_breakpoints(
        [{"role": "system", "content": SESSION_CONTEXT_MARKER + "tail"},
         {"role": "user", "content": [{"type": "text", "text": ""}]}], "sonnet-5-5")

    assert [p["text"] for p in out[0]["content"]] == [SESSION_CONTEXT_MARKER + "tail"]
    assert "cache_control" not in out[1]["content"][0]


HISTORY = [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "hello"},
    {"role": "user", "content": "more"},
]


def _passthrough(mock_openai, result):
    create = mock_openai.AsyncOpenAI.return_value.chat.completions.create = AsyncMock(return_value=result)
    return OpenAIProvider(api_key="k", flavor=OpenAIProvider.FLAVOR_MINDS_PASSTHROUGH), create


async def test_complete_marks_only_the_system_prompt():
    response = MagicMock()
    response.choices = [MagicMock(message=MagicMock(content="ok", tool_calls=None), finish_reason="stop")]
    with patch("anton.core.llm.openai.openai") as mock_openai:
        provider, create = _passthrough(mock_openai, response)
        await provider.complete(model="sonnet-5-5", system=SYSTEM, messages=HISTORY)

    sent = create.call_args.kwargs["messages"]
    assert all(p["cache_control"] == EPHEMERAL for p in sent[0]["content"])
    assert [m["content"] for m in sent[1:]] == ["hi", "hello", "more"]


async def test_stream_marks_the_messages():
    async def chunks():
        yield SimpleNamespace(usage=None, choices=[SimpleNamespace(
            delta=SimpleNamespace(content="ok", tool_calls=None), finish_reason="stop")])

    with patch("anton.core.llm.openai.openai") as mock_openai:
        provider, create = _passthrough(mock_openai, chunks())
        [e async for e in provider.stream(model="sonnet-5-5", system=SYSTEM, messages=HISTORY)]

    sent = create.call_args.kwargs["messages"]
    assert sent[1]["content"] == [{"type": "text", "text": "hi", "cache_control": EPHEMERAL}]
    assert sent[-1]["content"] == [{"type": "text", "text": "more", "cache_control": EPHEMERAL}]


PROXY = "http://llm-proxy.internal:4000/v1"


def _ok_response():
    response = MagicMock()
    response.choices = [MagicMock(message=MagicMock(content="ok", tool_calls=None), finish_reason="stop")]
    return response


def _marked(messages):
    return [m for m in messages if "cache_control" in str(m)]


async def test_a_claude_model_behind_another_proxy_gets_cache_marks():
    with patch("anton.core.llm.openai.openai") as mock_openai:
        create = mock_openai.AsyncOpenAI.return_value.chat.completions.create = AsyncMock(return_value=_ok_response())
        provider = OpenAIProvider(api_key="k", base_url=PROXY)
        await provider.complete(model="claude-opus-5-5", system=SYSTEM, messages=HISTORY)

    sent = create.call_args.kwargs["messages"]
    assert all(p["cache_control"] == EPHEMERAL for p in sent[0]["content"])
    assert [m["content"] for m in sent[1:]] == ["hi", "hello", "more"]


async def test_streaming_a_claude_model_behind_another_proxy_marks_the_messages():
    async def chunks():
        yield SimpleNamespace(usage=None, choices=[SimpleNamespace(
            delta=SimpleNamespace(content="ok", tool_calls=None), finish_reason="stop")])

    with patch("anton.core.llm.openai.openai") as mock_openai:
        create = mock_openai.AsyncOpenAI.return_value.chat.completions.create = AsyncMock(return_value=chunks())
        provider = OpenAIProvider(api_key="k", base_url=PROXY)
        [e async for e in provider.stream(model="opus-5-5", system=SYSTEM, messages=HISTORY)]

    sent = create.call_args.kwargs["messages"]
    assert sent[-1]["content"] == [{"type": "text", "text": "more", "cache_control": EPHEMERAL}]


async def test_other_models_behind_another_proxy_get_no_marks():
    with patch("anton.core.llm.openai.openai") as mock_openai:
        create = mock_openai.AsyncOpenAI.return_value.chat.completions.create = AsyncMock(return_value=_ok_response())
        provider = OpenAIProvider(api_key="k", base_url=PROXY)
        await provider.complete(model="gpt-6-luna", system=SYSTEM, messages=HISTORY)

    assert _marked(create.call_args.kwargs["messages"]) == []


async def test_a_proxy_that_refuses_cache_marks_is_retried_and_remembered():
    refused = oai_mod.BadRequestError(
        "Extra inputs are not permitted: cache_control",
        response=MagicMock(status_code=400, headers={}, request=MagicMock()),
        body={"error": {"message": "messages.0.content.0.cache_control: Extra inputs are not permitted"}},
    )
    anton_oai._CACHE_CONTROL_REFUSED.clear()
    try:
        with patch("anton.core.llm.openai.openai.AsyncOpenAI") as ctor:
            create = ctor.return_value.chat.completions.create = AsyncMock(
                side_effect=[refused, _ok_response(), _ok_response()])
            provider = OpenAIProvider(api_key="k", base_url=PROXY)
            first = await provider.complete(model="claude-opus-5-5", system=SYSTEM, messages=HISTORY)
            await provider.complete(model="claude-opus-5-5", system=SYSTEM, messages=HISTORY)

        assert first.content == "ok"
        calls = [c.kwargs["messages"] for c in create.call_args_list]
        assert _marked(calls[0]) and not _marked(calls[1]) and not _marked(calls[2])
        assert (PROXY, "claude-opus-5-5") in anton_oai._CACHE_CONTROL_REFUSED
    finally:
        anton_oai._CACHE_CONTROL_REFUSED.clear()


async def test_an_unrelated_bad_request_is_not_retried_without_marks():
    other = oai_mod.BadRequestError(
        "max_tokens too large",
        response=MagicMock(status_code=400, headers={}, request=MagicMock()),
        body={"error": {"message": "max_tokens: too large"}},
    )
    with patch("anton.core.llm.openai.openai.AsyncOpenAI") as ctor:
        create = ctor.return_value.chat.completions.create = AsyncMock(side_effect=[other])
        provider = OpenAIProvider(api_key="k", base_url=PROXY)
        with pytest.raises(oai_mod.BadRequestError):
            await provider.complete(model="claude-opus-5-5", system=SYSTEM, messages=HISTORY)

    assert create.call_count == 1
