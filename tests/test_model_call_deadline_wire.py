"""The model-call deadline against a real OpenAI SDK client on a real socket.

The OpenAI SDK drops SSE comment lines, so a gateway's `: keepalive` every few
seconds holds the connection open while the client sees nothing. The deadline
must still fire on such a call, and must not fire on one that keeps writing,
whether it writes text or thinking. The threaded stub serves every shape.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from anton.core.llm.client import LLMClient
from anton.core.llm.openai import OpenAIProvider
from anton.core.llm.provider import StreamComplete, StreamReasoningDelta, StreamTextDelta
from tests.e2e.stub_server import StubServer

DEADLINE_S = 0.5


@pytest.fixture
def stub():
    with StubServer() as server:
        yield server


def _client(stub: StubServer) -> LLMClient:
    provider = OpenAIProvider(
        api_key="stub-key",
        base_url=stub.base_url,
        flavor=OpenAIProvider.FLAVOR_OPENAI_COMPATIBLE_GENERIC,
    )
    client = LLMClient(
        planning_provider=provider, planning_model="stub-model",
        coding_provider=provider, coding_model="stub-model",
    )
    client.model_call_idle_timeout_s = DEADLINE_S
    return client


async def _drain(client: LLMClient) -> list:
    return [
        event
        async for event in client.plan_stream(
            system="s", messages=[{"role": "user", "content": "hi"}]
        )
    ]


async def _warm(client: LLMClient) -> None:
    """One call with the deadline off. The SDK's first request imports its
    chat resources and opens the connection, which on a loaded runner can eat
    the whole 0.5 s window before the first delta is sent."""
    client.model_call_idle_timeout_s = 0
    try:
        await _drain(client)
    finally:
        client.model_call_idle_timeout_s = DEADLINE_S


async def test_a_hold_with_keepalives_ends_at_the_deadline(stub):
    # A first call with the deadline off warms the SDK. Its first request
    # imports the chat resources and opens the connection, which on a loaded
    # machine would eat most of a 0.5 s window before the held request is sent.
    stub.script(streamed=["text:ok", "hold:3:done"], keepalive_s=0.05)
    client = _client(stub)
    text: list[str] = []

    try:
        client.model_call_idle_timeout_s = 0
        await _drain(client)
        client.model_call_idle_timeout_s = DEADLINE_S
        started = time.monotonic()

        async def _consume():
            async for event in client.plan_stream(
                system="s", messages=[{"role": "user", "content": "hi"}]
            ):
                if isinstance(event, StreamTextDelta):
                    text.append(event.text)

        try:
            await asyncio.wait_for(_consume(), timeout=5)
        except Exception as exc:  # noqa: BLE001 - the type is the assertion
            raised = exc
        else:
            raised = None
        elapsed = time.monotonic() - started
    finally:
        await client.aclose()

    assert stub.request_count >= 2, "the held request never reached the stub"
    assert raised is not None, f"the held call answered after {elapsed:.2f}s: {''.join(text)!r}"
    assert type(raised).__name__ == "ModelCallTimeoutError", repr(raised)
    assert elapsed < 0.8, f"took {elapsed:.2f}s against a {DEADLINE_S}s deadline"
    assert "done" not in "".join(text)
    assert stub.request_count == 2, "the deadline must not trigger an SDK retry"


async def test_a_trickling_stream_is_not_cut(stub):
    stub.script(streamed=["text:ok", "trickle:1.2:0.1"], keepalive_s=0)
    client = _client(stub)
    try:
        await _warm(client)
        events = await _drain(client)
    finally:
        await client.aclose()

    deltas = [e for e in events if isinstance(e, StreamTextDelta)]
    assert len(deltas) >= 8, "the trickle must outlast the deadline for this to mean anything"
    assert isinstance(events[-1], StreamComplete)


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
async def test_thinking_that_keeps_streaming_is_not_cut(stub, field):
    """OpenRouter and Ollama stream thinking as `delta.reasoning`, DeepSeek
    and vLLM as `delta.reasoning_content`. Either is the model writing, so a
    long think must restart the deadline like text does."""
    stub.script(streamed=["text:ok", f"trickle:1.2:0.1:{field}"], keepalive_s=0)
    client = _client(stub)
    try:
        await _warm(client)
        events = await _drain(client)
    finally:
        await client.aclose()

    thinking = [e for e in events if isinstance(e, StreamReasoningDelta)]
    assert len(thinking) >= 8, "the thinking must outlast the deadline for this to mean anything"
    assert isinstance(events[-1], StreamComplete)
    assert events[-1].response.content == "done"


async def test_a_request_with_no_response_headers_is_sent_again(stub):
    """A request written into a dead connection gets no headers at all. Its
    attempt is dropped at the headers deadline and the SDK sends it again on a
    new connection, long before the model-call deadline (ENG-4884)."""
    client = _client(stub)
    try:
        await _warm(client)
        client.model_call_idle_timeout_s = 30
        client.model_response_headers_timeout_s = 0.3
        stub.script(streamed=["stall:5", "text:done"], keepalive_s=0)
        before = stub.request_count
        started = time.monotonic()
        events = await asyncio.wait_for(_drain(client), timeout=10)
        elapsed = time.monotonic() - started
    finally:
        await client.aclose()

    assert isinstance(events[-1], StreamComplete)
    assert events[-1].response.content == "done"
    assert stub.request_count - before == 2, "the stalled attempt must be sent exactly once more"
    assert elapsed < 4, f"took {elapsed:.2f}s; the retry should follow the 0.3s headers deadline"


async def test_a_slow_first_token_after_headers_is_not_cut_by_the_headers_deadline(stub):
    """The headers deadline bounds the headers only: a model that thinks in
    silence after them is the model-call deadline's to judge."""
    client = _client(stub)
    try:
        await _warm(client)
        client.model_call_idle_timeout_s = 30
        client.model_response_headers_timeout_s = 0.3
        stub.script(streamed=["hold:1.0:done"], keepalive_s=0)
        before = stub.request_count
        events = await asyncio.wait_for(_drain(client), timeout=10)
    finally:
        await client.aclose()

    assert isinstance(events[-1], StreamComplete)
    assert events[-1].response.content == "done"
    assert stub.request_count - before == 1


async def test_a_stream_that_goes_quiet_after_it_started_is_a_retryable_drop(stub):
    """Silence for a whole deadline after the stream sent events is a dead
    connection, not a slow model: it is raised as a dropped stream, which the
    session retries, and it does not latch the turn's deadline (ENG-4884)."""
    from anton.core.llm.liveness import ModelCallTracker, arm_turn_tracker, disarm_turn_tracker
    from anton.core.llm.provider import is_stream_drop

    client = _client(stub)
    tracker = ModelCallTracker()
    token = arm_turn_tracker(tracker)
    try:
        await _warm(client)
        stub.script(streamed=["silent_args:3"], keepalive_s=0.05)
        got: list = []
        with pytest.raises(Exception) as caught:
            async for event in client.plan_stream(
                system="s",
                messages=[{"role": "user", "content": "hi"}],
                tools=[{"name": "scratchpad", "description": "d", "input_schema": {"type": "object"}}],
            ):
                got.append(event)
    finally:
        disarm_turn_tracker(token)
        await client.aclose()

    assert got, "the stream must have sent an event before it went quiet"
    assert is_stream_drop(caught.value), repr(caught.value)
    tracker.raise_if_expired()  # not latched: the session's retry gets a full deadline
