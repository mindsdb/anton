from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from anton.core.llm.openai import SESSION_CONTEXT_FRAME, OpenAIProvider, _with_session_context_as_user
from anton.core.llm.prompt_builder import SESSION_CONTEXT_MARKER

SYSTEM = "shared rules" + SESSION_CONTEXT_MARKER + "this project"
CONTEXT = SESSION_CONTEXT_FRAME + SESSION_CONTEXT_MARKER.strip() + "\nthis project"
HISTORY = [{"role": "user", "content": "hi"}]


def test_the_session_context_moves_to_a_leading_user_message():
    messages = [{"role": "system", "content": SYSTEM}, *HISTORY]

    out = _with_session_context_as_user(messages, "gpt-6-luna")

    assert out == [
        {"role": "system", "content": "shared rules"},
        {"role": "user", "content": CONTEXT},
        {"role": "user", "content": "hi"},
    ]
    assert messages[0]["content"] == SYSTEM


def test_two_projects_send_the_same_system_prompt():
    a = _with_session_context_as_user([{"role": "system", "content": "rules" + SESSION_CONTEXT_MARKER + "a"}], "gpt-6-luna")
    b = _with_session_context_as_user([{"role": "system", "content": "rules" + SESSION_CONTEXT_MARKER + "b"}], "gpt-6-luna")

    assert a[0] == b[0]


def test_claude_and_prompts_without_one_context_are_left_alone():
    claude = [{"role": "system", "content": SYSTEM}, *HISTORY]
    plain = [{"role": "system", "content": "rules only"}, *HISTORY]
    twice = [{"role": "system", "content": SYSTEM + SESSION_CONTEXT_MARKER + "again"}, *HISTORY]

    assert _with_session_context_as_user(claude, "sonnet-5-5") is claude
    assert _with_session_context_as_user(plain, "gpt-6-luna") is plain
    assert _with_session_context_as_user(twice, "gpt-6-luna") is twice
    assert _with_session_context_as_user([], "gpt-6-luna") == []


def _passthrough(mock_openai, result):
    create = mock_openai.AsyncOpenAI.return_value.chat.completions.create = AsyncMock(return_value=result)
    return OpenAIProvider(api_key="k", flavor=OpenAIProvider.FLAVOR_MINDS_PASSTHROUGH), create


async def test_complete_sends_the_context_as_a_user_message():
    response = MagicMock()
    response.choices = [MagicMock(message=MagicMock(content="ok", tool_calls=None), finish_reason="stop")]
    with patch("anton.core.llm.openai.openai") as mock_openai:
        provider, create = _passthrough(mock_openai, response)
        await provider.complete(model="gpt-6-luna", system=SYSTEM, messages=HISTORY)

    sent = create.call_args.kwargs["messages"]
    assert [m["content"] for m in sent] == ["shared rules", CONTEXT, "hi"]


async def test_stream_sends_the_context_as_a_user_message():
    async def chunks():
        yield SimpleNamespace(usage=None, choices=[SimpleNamespace(
            delta=SimpleNamespace(content="ok", tool_calls=None), finish_reason="stop")])

    with patch("anton.core.llm.openai.openai") as mock_openai:
        provider, create = _passthrough(mock_openai, chunks())
        [e async for e in provider.stream(model="gpt-6-luna", system=SYSTEM, messages=HISTORY)]

    sent = create.call_args.kwargs["messages"]
    assert [m["content"] for m in sent] == ["shared rules", CONTEXT, "hi"]
