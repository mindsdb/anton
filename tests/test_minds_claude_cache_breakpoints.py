from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from anton.core.llm.openai import (
    OpenAIProvider,
    _split_minds_session_context,
    _with_claude_cache_breakpoints,
)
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


def test_non_claude_minds_splits_session_context_into_first_user_string():
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "more"},
    ]

    out = _split_minds_session_context(messages, "gpt-luna-6")

    assert out[0] == {"role": "system", "content": "shared rules"}
    assert out[1]["role"] == "user"
    assert out[1]["content"] == (
        SESSION_CONTEXT_MARKER.lstrip("\n") + "this project\n\n---\n\nhi"
    )
    assert out[2:] == messages[2:]
    # Caller input is never mutated.
    assert messages[0]["content"] == SYSTEM
    assert messages[1]["content"] == "hi"


def test_non_claude_minds_splits_session_context_into_multimodal_user_list():
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    orig_parts = [{"type": "text", "text": "check this"}, image]
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": orig_parts},
    ]

    out = _split_minds_session_context(messages, "gpt-luna-6")

    assert out[0]["content"] == "shared rules"
    assert out[1]["content"] == [
        {"type": "text", "text": SESSION_CONTEXT_MARKER.lstrip("\n") + "this project"},
        {"type": "text", "text": "check this"},
        image,
    ]
    assert len(orig_parts) == 2


def test_split_minds_session_context_noop_guards():
    # Claude/Fable models are handled by _with_claude_cache_breakpoints instead.
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "hi"}]
    assert _split_minds_session_context(msgs, "sonnet-5-5") is msgs
    assert _split_minds_session_context(msgs, "fable") is msgs

    # Missing or duplicated marker is a no-op.
    no_marker = [{"role": "system", "content": "shared rules"}, {"role": "user", "content": "hi"}]
    assert _split_minds_session_context(no_marker, "gpt-luna-6") is no_marker
    dup_marker = [
        {"role": "system", "content": SYSTEM + SESSION_CONTEXT_MARKER + "extra"},
        {"role": "user", "content": "hi"},
    ]
    assert _split_minds_session_context(dup_marker, "gpt-luna-6") is dup_marker

    # Non-user second message or empty half is a no-op.
    non_user = [{"role": "system", "content": SYSTEM}, {"role": "assistant", "content": "ok"}]
    assert _split_minds_session_context(non_user, "gpt-luna-6") is non_user
    empty_static = [{"role": "system", "content": SESSION_CONTEXT_MARKER + "tail"}, {"role": "user", "content": "hi"}]
    assert _split_minds_session_context(empty_static, "gpt-luna-6") is empty_static

    # Operator Memory rules stay in role=system to preserve operator precedence.
    op_sys = "shared rules" + SESSION_CONTEXT_MARKER + "## Operator Memory — Rules\n- Never do X"
    op_msgs = [{"role": "system", "content": op_sys}, {"role": "user", "content": "hi"}]
    assert _split_minds_session_context(op_msgs, "gpt-luna-6") is op_msgs


async def test_stream_and_complete_split_session_context_for_non_claude_on_mindshub():
    async def chunks():
        yield SimpleNamespace(usage=None, choices=[SimpleNamespace(
            delta=SimpleNamespace(content="ok", tool_calls=None), finish_reason="stop")])

    with patch("anton.core.llm.openai.openai") as mock_openai:
        provider, create = _passthrough(mock_openai, chunks())
        [e async for e in provider.stream(model="gpt-luna-6", system=SYSTEM, messages=HISTORY)]

    sent = create.call_args.kwargs["messages"]
    assert sent[0] == {"role": "system", "content": "shared rules"}
    assert sent[1]["content"].startswith(SESSION_CONTEXT_MARKER.lstrip("\n") + "this project")
    assert sent[1]["content"].endswith("\n\n---\n\nhi")
    assert sent[2:] == [{"role": "assistant", "content": "hello"}, {"role": "user", "content": "more"}]

    # One-off complete() on MindsHub also splits session context for non-Claude models.
    response = MagicMock()
    response.choices = [MagicMock(message=MagicMock(content="ok", tool_calls=None), finish_reason="stop")]
    with patch("anton.core.llm.openai.openai") as mock_openai:
        provider, create = _passthrough(mock_openai, response)
        await provider.complete(model="gpt-luna-6", system=SYSTEM, messages=HISTORY)
    complete_sent = create.call_args.kwargs["messages"]
    assert complete_sent[0] == {"role": "system", "content": "shared rules"}
    assert complete_sent[1]["content"].startswith(SESSION_CONTEXT_MARKER.lstrip("\n") + "this project")

    # Non-MindsHub generic BYOK must NOT rewrite messages.
    with patch("anton.core.llm.openai.openai") as mock_openai:
        create = mock_openai.AsyncOpenAI.return_value.chat.completions.create = AsyncMock(return_value=response)
        generic = OpenAIProvider(api_key="k", flavor=OpenAIProvider.FLAVOR_OPENAI_COMPATIBLE_GENERIC)
        await generic.complete(model="gpt-luna-6", system=SYSTEM, messages=HISTORY)
    generic_sent = create.call_args.kwargs["messages"]
    assert generic_sent[0] == {"role": "system", "content": SYSTEM}
    assert generic_sent[1] == {"role": "user", "content": "hi"}
