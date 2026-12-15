"""Factory observation at the SDK boundary, including incomplete and retried calls."""

import asyncio
import json
from contextlib import contextmanager, nullcontext

import httpx2
import pytest

from anton.core.llm.openai import OpenAIProvider
from anton.core.llm.provider import ProviderUsageRecord, TransientProviderError, artifact_usage, observe_usage
from anton.core.llm.tracing import TraceContext, call_role, reset_trace_context, set_trace_context

MODEL = "gpt-sol-6-1"
MESSAGES = [{"role": "user", "content": "hi"}]
MINDSHUB = "https://api.mindshub.ai/v1"


@contextmanager
def chat_trace(session_id="conversation"):
    token = set_trace_context(TraceContext(session_id=session_id))
    try:
        yield
    finally:
        reset_trace_context(token)


def chat_response():
    return {
        "id": "chat-ok", "object": "chat.completion", "created": 1, "model": "claude-opus-5-5",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 14, "completion_tokens": 6, "total_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": 4, "cache_write_tokens": 3},
            "completion_tokens_details": {"reasoning_tokens": 2},
        },
    }


def event_stream(*frames):
    payload = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"
    return httpx2.Response(200, content=payload, headers={"Content-Type": "text/event-stream"})


@pytest.fixture
async def provider_factory(monkeypatch):
    providers = []

    def make(handler, base_url=MINDSHUB, **options):
        monkeypatch.setattr("anton.core.llm.openai._http_client",
                            lambda **_: httpx2.AsyncClient(transport=httpx2.MockTransport(handler), trust_env=False))
        provider = OpenAIProvider(api_key="test", base_url=base_url, **options)
        provider._client = provider._client.with_options(max_retries=0)
        providers.append(provider)
        return provider

    yield make

    for provider in providers:
        await provider.aclose()


@pytest.mark.parametrize(
    ("model", "observing", "disable_failover", "base_url", "expect_header"),
    [(MODEL, True, True, MINDSHUB, True), ("glm-flash-5-3", True, True, MINDSHUB, True),
     ("another", True, True, MINDSHUB, False), (MODEL, False, True, MINDSHUB, False),
     (MODEL, True, False, MINDSHUB, False), (MODEL, True, True, "https://custom.example/v1", False)],
)
async def test_factory_headers_and_payer(provider_factory, model, observing, disable_failover, base_url, expect_header):
    requests, recorded, started = [], [], []

    def reply(request):
        requests.append(request)
        return httpx2.Response(200, json=chat_response())

    provider = provider_factory(reply, base_url)
    if base_url != MINDSHUB:
        provider.usage_provider = "gemini"
    observation = (observe_usage(recorded.append, disable_model_failover=disable_failover,
                                 on_gateway_request=started.append) if observing else nullcontext())
    with observation, chat_trace(), artifact_usage(), call_role("planning"):
        response = await provider.complete(model=model, system="", messages=MESSAGES)
    (request,) = requests
    assert request.headers.get("x-mindshub-allow-failover") == ("false" if expect_header else None)
    assert started == (["conversation"] if observing and base_url == MINDSHUB else [])
    if not observing:
        assert recorded == []
        return
    (record,) = recorded
    assert isinstance(record, ProviderUsageRecord)
    assert (record.model, record.served_model, record.request_id) == (model, "claude-opus-5-5", "chat-ok")
    assert record.role == "artifact_planning"
    assert record.provider == ("mindshub" if base_url == MINDSHUB else "gemini")
    assert record.gateway_session_id == ("conversation" if base_url == MINDSHUB else None)
    assert (record.input_tokens, record.cache_read_tokens, record.cache_creation_tokens) == (7, 4, 3)
    assert (record.output_tokens, record.reasoning_tokens, record.status) == (6, 2, "ok")
    assert record.timestamp.utcoffset().total_seconds() == 0
    assert (record.latency_ms, record.timestamp) == (response.usage.latency_ms, response.usage.timestamp)


async def test_first_chunk_failure_and_retry_produce_two_distinct_records(provider_factory):
    partial = {"id": "chat-cut", "object": "chat.completion.chunk", "created": 1, "model": MODEL,
               "choices": [{"index": 0, "delta": {"content": "partial"}, "finish_reason": None}]}
    failure = {"error": {"message": "test interruption", "type": "server_error"}}
    success = {**partial, "id": "chat-retry", "usage": chat_response()["usage"],
               "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]}
    replies = iter([event_stream(partial, failure), event_stream(success)])
    provider = provider_factory(lambda request: next(replies))
    recorded = []
    with observe_usage(recorded.append), chat_trace():
        with pytest.raises(TransientProviderError):
            async for _ in provider.stream(model=MODEL, system="", messages=MESSAGES):
                pass
        async for _ in provider.stream(model=MODEL, system="", messages=MESSAGES):
            pass
    assert [(r.request_id, r.status, r.reasoning_tokens) for r in recorded] == [
        ("chat-cut", "error", 0), ("chat-retry", "ok", 2),
    ]


async def test_failure_before_start_writes_no_request_and_billed_bad_reply_counts(provider_factory):
    billed = chat_response()
    billed["choices"][0]["message"]["content"] = ""
    billed["choices"][0]["finish_reason"] = None
    replies = iter([httpx2.Response(503, json={"error": {"message": "unavailable"}}),
                    httpx2.Response(200, json=billed)])
    provider = provider_factory(lambda request: next(replies))
    recorded = []
    with observe_usage(recorded.append), chat_trace():
        with pytest.raises(TransientProviderError):
            async for _ in provider.stream(model=MODEL, system="", messages=MESSAGES):
                pass
        with pytest.raises(TransientProviderError):
            await provider.complete(model=MODEL, system="", messages=MESSAGES)
    assert [(r.request_id, r.status, r.input_tokens) for r in recorded] == [("chat-ok", "ok", 7)]


async def test_observer_is_inherited_only_by_its_own_late_task(provider_factory):
    provider = provider_factory(lambda request: httpx2.Response(200, json=chat_response()))
    recorded, started = [], []
    release = asyncio.Event()

    async def run():
        await release.wait()
        return await provider.complete(model="model", system="", messages=MESSAGES)

    with observe_usage(recorded.append, on_gateway_request=started.append), chat_trace(session_id=None):
        task = asyncio.create_task(run())
    ordinary = asyncio.create_task(run())
    release.set()
    await asyncio.gather(task, ordinary)
    assert len(recorded) == 1
    assert recorded[0].gateway_session_id is None
    assert started == []


@pytest.mark.parametrize("streaming", [True, False])
async def test_responses_counts_native_search_and_reasoning(provider_factory, streaming):
    from tests.test_responses_wire import _response, _sse, _text_events

    message = {"type": "message", "id": "msg", "role": "assistant", "content": [
        {"type": "output_text", "text": "ok", "annotations": []}], "status": "completed"}
    searches = [{"type": "web_search_call", "status": "completed", "id": f"ws-{i}",
                 "action": {"type": "search", "query": "example"}} for i in (1, 2)]
    response = _response("completed", [*searches, message])
    response["usage"] = {**response["usage"], "output_tokens_details": {"reasoning_tokens": 7}}
    if streaming:
        wire = httpx2.Response(200, content=_sse(*_text_events("ok"), {"type": "response.completed",
                               "response": response}), headers={"Content-Type": "text/event-stream"})
    else:
        wire = httpx2.Response(200, json=response)
    provider = provider_factory(lambda request: wire, base_url="https://api.openai.com/v1",
                                flavor=OpenAIProvider.FLAVOR_OPENAI)
    recorded = []
    with observe_usage(recorded.append), call_role("coding"), artifact_usage():
        if streaming:
            async for _ in provider.stream(model=MODEL, system="", messages=MESSAGES):
                pass
        else:
            await provider.complete(model=MODEL, system="", messages=MESSAGES)
    (record,) = recorded
    assert (record.request_id, record.provider, record.role) == ("resp_1", "openai", "artifact_coding")
    assert (record.output_tokens, record.reasoning_tokens, record.web_search_requests) == (16, 7, 2)


async def test_anthropic_native_search_is_counted_from_server_tool_usage():
    from anthropic.types import Message

    from tests.test_usage_log import _anthropic
    from unittest.mock import AsyncMock

    message = Message.model_validate({
        "id": "msg-direct", "type": "message", "role": "assistant",
        "content": [{"type": "text", "text": "ok"}], "model": "claude-opus-5-5",
        "stop_reason": "end_turn", "usage": {
            "input_tokens": 12, "output_tokens": 8, "cache_creation_input_tokens": 9,
            "cache_read_input_tokens": 13,
            "server_tool_use": {"web_search_requests": 2, "web_fetch_requests": 0},
        },
    })
    records = []
    with _anthropic(create=AsyncMock(return_value=message)) as provider, observe_usage(records.append):
        await provider.complete(model=message.model, system="", messages=MESSAGES)
    (record,) = records
    assert (record.provider, record.request_id, record.web_search_requests) == ("anthropic", "msg-direct", 2)
    assert (record.input_tokens, record.output_tokens, record.cache_creation_tokens, record.cache_read_tokens) == (
        12, 8, 9, 13,
    )


async def test_image_reply_metadata_and_both_image_token_lanes(provider_factory):
    from tests.test_image_generation import Gateway, LIVE_USAGE, PNG_B64

    usage = {**LIVE_USAGE, "input_tokens": 19, "input_tokens_details": {"text_tokens": 16, "image_tokens": 3}}
    gateway = Gateway(body={"id": "image-reply", "model": "gpt-image-2.6-flare", "created": 1,
                            "data": [{"b64_json": PNG_B64}], "usage": usage})
    records, starts = [], []
    provider = provider_factory(gateway.handler)
    with chat_trace(), observe_usage(records.append, on_gateway_request=starts.append):
        await provider.generate_image(model="gpt-image-2.6-flare", prompt="draw")
    (record,) = records
    assert (record.request_id, record.served_model, record.gateway_session_id) == (
        "image-reply", "gpt-image-2.6-flare", "conversation",
    )
    assert starts == ["conversation"]
    assert (record.input_tokens, record.image_input_tokens, record.image_output_tokens) == (16, 3, 824)


@pytest.mark.parametrize("bad_id", [None, "", {"unexpected": "object"}, "bad\nidentifier"])
def test_malformed_provider_envelope_retains_an_unpriced_call_with_its_own_identity(bad_id):
    record = ProviderUsageRecord(model="requested", served_model={"not": "a model"}, provider="gemini",
                                 request_id=bad_id, input_tokens=2**63)
    assert record.served_model == "unknown"
    assert record.request_id.startswith("anton-")
    assert (record.status, record.input_tokens) == ("error", 0)


async def test_long_upstream_ids_survive_and_missing_model_does_not_interrupt_the_turn(provider_factory):
    reply = chat_response()
    reply["id"] = "id" * 400
    reply["model"] = "upstream-name" * 50
    records = []
    provider = provider_factory(lambda request: httpx2.Response(200, json=reply))
    with observe_usage(records.append):
        await provider.complete(model=MODEL, system="", messages=MESSAGES)
        reply.pop("model")
        await provider.complete(model=MODEL, system="", messages=MESSAGES)
    assert (records[0].request_id, records[0].served_model) == ("id" * 400, "upstream-name" * 50)
    assert records[1].served_model is None


@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("streaming", [False, True])
async def test_accepted_key_call_without_usage_keeps_the_reply_id_and_skips_diagnostic_zeros(
    provider_factory, api, streaming,
):
    from tests.test_responses_wire import _response, _sse, _text_events

    if api == "chat":
        body = chat_response()
        body.pop("usage")
        chunk = {**body, "object": "chat.completion.chunk", "choices": [
            {"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]}
        wire = event_stream(chunk) if streaming else httpx2.Response(200, json=body)
        flavor = OpenAIProvider.FLAVOR_OPENAI_COMPATIBLE_GENERIC
    else:
        body = _response("completed", [{"type": "message", "id": "msg", "role": "assistant",
                         "status": "completed", "content": [{"type": "output_text", "text": "ok", "annotations": []}]}])
        body.pop("usage")
        wire = (httpx2.Response(200, content=_sse(*_text_events("ok"), {"type": "response.completed", "response": body}),
                               headers={"Content-Type": "text/event-stream"}) if streaming else httpx2.Response(200, json=body))
        flavor = OpenAIProvider.FLAVOR_OPENAI
    provider = provider_factory(lambda request: wire, base_url="https://key.example/v1", flavor=flavor)
    observed, diagnostics = [], []
    provider.usage_sink = diagnostics.append
    with observe_usage(observed.append):
        if streaming:
            async for _ in provider.stream(model=MODEL, system="", messages=MESSAGES):
                pass
        else:
            result = await provider.complete(model=MODEL, system="", messages=MESSAGES)
            assert result.content == "ok"
    (record,) = observed
    assert (record.request_id, record.status, record.gateway_session_id) == (body["id"], "error", None)
    assert diagnostics == []


@pytest.mark.parametrize("has_image", [True, False])
async def test_image_reply_without_usage_is_unpriced_even_when_the_picture_is_rejected(provider_factory, has_image):
    from anton.core.llm.images import ImageGenerationError
    from tests.test_image_generation import Gateway, PNG_B64

    gateway = Gateway(body={"created": 1, "id": "image-no-usage", "data": [{"b64_json": PNG_B64}] if has_image else []})
    provider = provider_factory(gateway.handler)
    observed, diagnostics = [], []
    provider.usage_sink = diagnostics.append
    with observe_usage(observed.append), chat_trace():
        if has_image:
            image = await provider.generate_image(model="image-model", prompt="draw")
            assert image.usage.request_id == "image-no-usage"
        else:
            with pytest.raises(ImageGenerationError) as caught:
                await provider.generate_image(model="image-model", prompt="draw")
            assert caught.value.usage.request_id == "image-no-usage"
    (record,) = observed
    assert (record.request_id, record.status, record.gateway_session_id) == ("image-no-usage", "error", "conversation")
    assert len(diagnostics) == 1


@pytest.mark.parametrize("final", [False, True])
async def test_anthropic_key_stream_prices_only_final_usage_and_retains_partial_diagnostics(monkeypatch, final):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    import anthropic
    from anton.core.llm.anthropic import AnthropicProvider
    from tests.test_usage_log import _AnthropicStream, _TEXT_DELTA, _connection_lost

    start = SimpleNamespace(type="message_start", message=SimpleNamespace(
        id="anthropic-start", model="claude-served", usage=SimpleNamespace(input_tokens=17, output_tokens=1)))
    events = [start, _TEXT_DELTA]
    if final:
        events.append(SimpleNamespace(type="message_delta", delta=SimpleNamespace(stop_reason="end_turn"),
                                      usage=SimpleNamespace(output_tokens=8)))
    client = Mock()
    client.messages.create = AsyncMock(return_value=_AnthropicStream(events, then_raise=None if final else _connection_lost()))
    monkeypatch.setattr(anthropic, "AsyncAnthropic", lambda **kwargs: client)
    provider = AnthropicProvider(api_key="fixture")
    observed, diagnostics = [], []
    provider.usage_sink = diagnostics.append
    with observe_usage(observed.append), (nullcontext() if final else pytest.raises(TransientProviderError)):
        async for _ in provider.stream(model="claude-alias", system="", messages=MESSAGES):
            pass
    (record,) = observed
    assert (record.request_id, record.served_model, record.provider) == ("anthropic-start", "claude-served", "anthropic")
    assert (record.status, record.output_tokens) == (("ok", 8) if final else ("error", 1))
    assert [(r["input"], r["output"]) for r in diagnostics] == [(17, 8 if final else 1)]


async def test_anthropic_key_reply_without_usage_remains_readable_and_unpriced():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from tests.test_usage_log import _anthropic

    body = SimpleNamespace(id="message-no-usage", model="claude-served", stop_reason="end_turn",
                           content=[SimpleNamespace(type="text", text="answer")])
    observed, diagnostics = [], []
    with _anthropic(create=AsyncMock(return_value=body)) as provider, observe_usage(observed.append):
        provider.usage_sink = diagnostics.append
        result = await provider.complete(model="claude", system="", messages=MESSAGES)
    assert result.content == "answer"
    assert [(record.request_id, record.status) for record in observed] == [("message-no-usage", "error")]
    assert diagnostics == []
