from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from anton.core.llm.openai import OpenAIProvider, _with_minds_non_claude_cache_boundary
from anton.core.llm.prompt_builder import SESSION_CONTEXT_MARKER

SYSTEM = "shared rules" + SESSION_CONTEXT_MARKER + "this project"
HISTORY = [{"role": "user", "content": "hi"}]


def test_the_session_context_moves_to_a_leading_user_message():
    messages = [{"role": "system", "content": SYSTEM}, *HISTORY]

    out = _with_minds_non_claude_cache_boundary(messages, "gpt-6-luna")

    assert [m["role"] for m in out] == ["system", "user", "user"]
    assert out[0]["content"] == "shared rules"
    assert "this project" in out[1]["content"]
    assert out[2] == HISTORY[0]
    assert messages[0]["content"] == SYSTEM


def test_two_projects_send_the_same_system_prompt():
    a = _with_minds_non_claude_cache_boundary(
        [{"role": "system", "content": "rules" + SESSION_CONTEXT_MARKER + "a"}], "gpt-6-luna"
    )
    b = _with_minds_non_claude_cache_boundary(
        [{"role": "system", "content": "rules" + SESSION_CONTEXT_MARKER + "b"}], "gpt-6-luna"
    )

    assert a[0] == b[0]


def test_claude_and_prompts_without_one_context_are_left_alone():
    claude = [{"role": "system", "content": SYSTEM}, *HISTORY]
    plain = [{"role": "system", "content": "rules only"}, *HISTORY]
    twice = [{"role": "system", "content": SYSTEM + SESSION_CONTEXT_MARKER + "again"}, *HISTORY]

    assert _with_minds_non_claude_cache_boundary(claude, "sonnet-5-5") is claude
    assert _with_minds_non_claude_cache_boundary(plain, "gpt-6-luna") is plain
    assert _with_minds_non_claude_cache_boundary(twice, "gpt-6-luna") is twice
    assert _with_minds_non_claude_cache_boundary([], "gpt-6-luna") == []


def _passthrough(mock_openai, result):
    create = mock_openai.AsyncOpenAI.return_value.chat.completions.create = AsyncMock(return_value=result)
    return OpenAIProvider(api_key="k", flavor=OpenAIProvider.FLAVOR_MINDS_PASSTHROUGH), create


def _assert_context_is_a_user_message(sent):
    assert sent[0]["role"] == "system"
    assert sent[0]["content"] == "shared rules"
    assert sent[1]["role"] == "user"
    assert "this project" in sent[1]["content"]
    assert sent[-1]["content"] == "hi"


async def test_complete_sends_the_context_as_a_user_message():
    response = MagicMock()
    response.choices = [MagicMock(message=MagicMock(content="ok", tool_calls=None), finish_reason="stop")]
    with patch("anton.core.llm.openai.openai") as mock_openai:
        provider, create = _passthrough(mock_openai, response)
        await provider.complete(model="gpt-6-luna", system=SYSTEM, messages=HISTORY)

    _assert_context_is_a_user_message(create.call_args.kwargs["messages"])


async def test_stream_sends_the_context_as_a_user_message():
    async def chunks():
        yield SimpleNamespace(usage=None, choices=[SimpleNamespace(
            delta=SimpleNamespace(content="ok", tool_calls=None), finish_reason="stop")])

    with patch("anton.core.llm.openai.openai") as mock_openai:
        provider, create = _passthrough(mock_openai, chunks())
        [e async for e in provider.stream(model="gpt-6-luna", system=SYSTEM, messages=HISTORY)]

    _assert_context_is_a_user_message(create.call_args.kwargs["messages"])
