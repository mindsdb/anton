"""ENG-6076: the web sources a search found reach the host as `StreamWebSources`.

The provider readers run the real SDKs against a local scripted endpoint, so the
SDKs' own parsing of each wire shape is in the path. The session tests run a fake
model; the scratchpad round trip runs a real local pad.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from anton.chat_session import get_runtime_factory
from anton.core.backends.base import Cell
from anton.core.backends.local import LocalScratchpadRuntime, _pad_web_sources
from anton.core.backends.wire import WEB_SOURCES_MARKER
from anton.core.llm.anthropic import AnthropicProvider
from anton.core.llm.openai import OpenAIProvider
from anton.core.llm.provider import (
    LLMResponse,
    StreamComplete,
    StreamTaskProgress,
    StreamTextDelta,
    StreamToolUseStart,
    StreamWebSources,
    ToolCall,
    Usage,
)
from anton.core.llm.web_sources import (
    MAX_WEB_SOURCE_SNIPPET,
    MAX_WEB_SOURCES,
    merge_web_sources,
    web_sources_event,
    web_sources_wire,
)
from anton.core.session import ChatSession, ChatSessionConfig, _VerifierVerdict
from anton.core.tools import web_tools
from anton.core.tools.registry import ToolOutcome
from anton.core.tools.tool_defs import ToolDef
from tests.conftest import make_mock_llm


# ── the event ────────────────────────────────────────────────────────────────


def test_the_event_is_normalized_and_capped():
    sources = [{"url": f"https://example.com/{i}", "title": f" T\n{i} ", "snippet": "x" * 1000} for i in range(15)]
    sources.insert(1, {"url": "https://example.com/0", "title": "repeat", "published_date": "2026-12-01"})
    sources.insert(2, {"url": "javascript:alert(1)", "title": "not a page"})
    sources.insert(3, "not a dict")
    event = web_sources_event(tool_use_id="t1", query="  mars  ", sources=sources, cited_urls=["ftp://x", "https://a.b"])
    assert event.tool_use_id == "t1" and event.query == "mars"
    assert len(event.sources) == MAX_WEB_SOURCES
    assert [s["url"] for s in event.sources][:2] == ["https://example.com/0", "https://example.com/1"]
    assert event.sources[0]["title"] == "T 0"
    assert all(len(s["snippet"]) <= MAX_WEB_SOURCE_SNIPPET for s in event.sources)
    assert event.sources[0]["published_date"] == "2026-12-01"  # filled in from the repeat
    assert event.cited_urls == ["https://a.b"]


def test_nothing_to_show_is_no_event_and_garbage_never_raises():
    assert web_sources_event(tool_use_id=None, query="q", sources=[]) is None
    assert web_sources_event(tool_use_id=None, query="q", sources=[{"url": "nope"}]) is None
    assert web_sources_event(tool_use_id=object(), query=object(), sources=object(), cited_urls=5) is None


# ── Anthropic: server_tool_use + web_search_tool_result + citations ──────────


class _Endpoint:
    """Serves one scripted reply per POST and records each request body."""

    def __init__(self):
        self.replies, self.requests = [], []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                owner.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                kind, payload = owner.replies.pop(0)
                data = payload if kind == "sse" else json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream" if kind == "sse" else "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"


@pytest.fixture
def endpoint():
    e = _Endpoint()
    yield e
    e.server.shutdown()


def _sse(*events, named=True):
    out = ""
    for e in events:
        if named:
            out += f"event: {e['type']}\n"
        out += f"data: {json.dumps(e)}\n\n"
    return out.encode()


_PAGES = [
    {"type": "web_search_result", "url": "https://nasa.gov/rover", "title": "Rover news",
     "encrypted_content": "opaque", "page_age": "2 days ago"},
    {"type": "web_search_result", "url": "https://esa.int/mars", "title": "ESA on Mars",
     "encrypted_content": "opaque", "page_age": None},
]
_CITATION = {"type": "web_search_result_location", "url": "https://nasa.gov/rover", "title": "Rover news",
             "cited_text": "Perseverance collected its 30th sample.", "encrypted_index": "e1"}
_ANSWER = "Perseverance collected a new sample."


def _anthropic_stream():
    usage = {"input_tokens": 10, "output_tokens": 1}
    return _sse(
        {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant",
                                              "model": "claude-test", "content": [], "stop_reason": None,
                                              "stop_sequence": None, "usage": usage}},
        {"type": "content_block_start", "index": 0,
         "content_block": {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "input_json_delta", "partial_json": '{"query": "mars rover"}'}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1,
         "content_block": {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": _PAGES}},
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "citations_delta", "citation": _CITATION}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "text_delta", "text": _ANSWER}},
        {"type": "content_block_stop", "index": 2},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
         "usage": {"output_tokens": 20}},
        {"type": "message_stop"},
    )


async def test_anthropic_stream_yields_the_search_results_then_the_citations(endpoint, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", endpoint.url)
    endpoint.replies.append(("sse", _anthropic_stream()))
    provider = AnthropicProvider(api_key="k")
    events = [e async for e in provider.stream(
        model="claude-test", system="s", messages=[{"role": "user", "content": "news?"}],
        native_web_tools={"web_search"},
    )]
    found = [e for e in events if isinstance(e, StreamWebSources)]
    assert found[0] == StreamWebSources(
        tool_use_id="srvtoolu_1", query="mars rover",
        sources=[
            {"url": "https://nasa.gov/rover", "title": "Rover news", "snippet": "", "published_date": "2 days ago"},
            {"url": "https://esa.int/mars", "title": "ESA on Mars", "snippet": "", "published_date": None},
        ],
        cited_urls=[],
    )
    assert found[1].tool_use_id == "srvtoolu_1" and found[1].cited_urls == ["https://nasa.gov/rover"]
    assert found[1].sources[0]["snippet"] == "Perseverance collected its 30th sample."
    # The search is no step of its own, and the answer and the model's input are unchanged.
    assert not any(isinstance(e, StreamToolUseStart) for e in events)
    (done,) = [e for e in events if isinstance(e, StreamComplete)]
    assert done.response.content == _ANSWER and done.response.tool_calls == []
    assert events.index(found[1]) < events.index(done)


async def test_anthropic_complete_carries_the_sources_on_the_response(endpoint, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", endpoint.url)
    endpoint.replies.append(("json", {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-test",
        "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 20},
        "content": [
            {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "mars rover"}},
            {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": _PAGES},
            {"type": "text", "text": _ANSWER, "citations": [_CITATION]},
        ],
    }))
    response = await AnthropicProvider(api_key="k").complete(
        model="claude-test", system="s", messages=[{"role": "user", "content": "news?"}],
        native_web_tools={"web_search"},
    )
    assert response.content == _ANSWER
    results, cited = response.web_sources
    assert (results.tool_use_id, results.query, len(results.sources)) == ("srvtoolu_1", "mars rover", 2)
    assert cited.cited_urls == ["https://nasa.gov/rover"]


async def test_an_anthropic_search_error_is_no_event(endpoint, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", endpoint.url)
    endpoint.replies.append(("json", {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-test",
        "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 20},
        "content": [
            {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "q"}},
            {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1",
             "content": {"type": "web_search_tool_result_error", "error_code": "max_uses_exceeded"}},
            {"type": "text", "text": "No luck."},
        ],
    }))
    response = await AnthropicProvider(api_key="k").complete(
        model="claude-test", system="s", messages=[{"role": "user", "content": "q"}],
    )
    assert response.content == "No luck." and response.web_sources == ()


# ── OpenAI Responses (BYOK): web_search_call items + url_citation ────────────


def _responses_body(status="completed"):
    return {
        "id": "resp_1", "object": "response", "created_at": 0, "model": "gpt-test", "status": status,
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "usage": {"input_tokens": 5, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 5,
                  "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 10},
        "output": [
            {"type": "web_search_call", "id": "ws_1", "status": "completed",
             "action": {"type": "search", "query": "mars rover",
                        "sources": [{"type": "url", "url": "https://nasa.gov/rover"}]}},
            {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [
                {"type": "output_text", "text": _ANSWER, "annotations": [
                    {"type": "url_citation", "url": "https://esa.int/mars", "title": "ESA on Mars",
                     "start_index": 0, "end_index": 12}]}]},
        ],
    }


def _openai(endpoint, flavor):
    return OpenAIProvider(api_key="k", base_url=endpoint.url + "/v1", flavor=flavor)


async def test_responses_stream_yields_each_search_call_and_the_citations(endpoint):
    body = _responses_body()
    endpoint.replies.append(("sse", _sse(
        {"type": "response.created", "sequence_number": 0, "response": {**body, "status": "in_progress", "output": []}},
        {"type": "response.output_item.done", "sequence_number": 1, "output_index": 0, "item": body["output"][0]},
        {"type": "response.output_text.delta", "sequence_number": 2, "item_id": "msg_1", "output_index": 1,
         "content_index": 0, "delta": _ANSWER, "logprobs": []},
        {"type": "response.completed", "sequence_number": 3, "response": body},
    )))
    events = [e async for e in _openai(endpoint, OpenAIProvider.FLAVOR_OPENAI).stream(
        model="gpt-test", system="s", messages=[{"role": "user", "content": "news?"}],
        native_web_tools={"web_search"},
    )]
    found = [e for e in events if isinstance(e, StreamWebSources)]
    # The completed response repeats ws_1; it is reported once.
    assert [(e.tool_use_id, e.query, [s["url"] for s in e.sources], e.cited_urls) for e in found] == [
        ("ws_1", "mars rover", ["https://nasa.gov/rover"], []),
        ("ws_1", "mars rover", ["https://esa.int/mars"], ["https://esa.int/mars"]),
    ]
    (done,) = [e for e in events if isinstance(e, StreamComplete)]
    assert done.response.content == _ANSWER


async def test_responses_complete_carries_the_sources_on_the_response(endpoint):
    endpoint.replies.append(("json", _responses_body()))
    response = await _openai(endpoint, OpenAIProvider.FLAVOR_OPENAI).complete(
        model="gpt-test", system="s", messages=[{"role": "user", "content": "news?"}],
        native_web_tools={"web_search"},
    )
    assert [e.cited_urls for e in response.web_sources] == [[], ["https://esa.int/mars"]]
    assert response.content == _ANSWER


# ── MindsHub chat-completions passthrough: message.annotations ───────────────

_CHAT_ANNOTATIONS = [
    {"type": "url_citation", "url_citation": {"url": "https://nasa.gov/rover", "title": "Rover news",
                                              "start_index": 0, "end_index": 12}},
    {"type": "url_citation", "url_citation": {"url": "https://nasa.gov/rover", "title": "Rover news",
                                              "start_index": 20, "end_index": 30}},
    {"type": "something_else"},
]


async def test_mindshub_chat_complete_reads_the_annotations(endpoint):
    endpoint.replies.append(("json", {
        "id": "c1", "object": "chat.completion", "created": 0, "model": "mindshub_air",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": _ANSWER, "annotations": _CHAT_ANNOTATIONS}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
    }))
    response = await _openai(endpoint, OpenAIProvider.FLAVOR_MINDS_PASSTHROUGH).complete(
        model="mindshub_air", system="s", messages=[{"role": "user", "content": "news?"}],
        native_web_tools={"web_search"},
    )
    assert response.content == _ANSWER
    (event,) = response.web_sources
    assert event == StreamWebSources(
        tool_use_id=None, query=None,
        sources=[{"url": "https://nasa.gov/rover", "title": "Rover news", "snippet": "", "published_date": None}],
        cited_urls=["https://nasa.gov/rover"],
    )
    # The request the model got is the one it got before: no extra fields.
    assert set(endpoint.requests[0]) >= {"model", "messages", "tools"}
    assert {"type": "web_search"} in endpoint.requests[0]["tools"]


async def test_mindshub_chat_stream_reads_annotations_on_a_delta(endpoint):
    def chunk(delta, finish=None):
        return {"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "mindshub_air",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    endpoint.replies.append(("sse", _sse(
        chunk({"role": "assistant", "content": _ANSWER}),
        chunk({"annotations": _CHAT_ANNOTATIONS}, finish="stop"),
        named=False,
    ) + b"data: [DONE]\n\n"))
    events = [e async for e in _openai(endpoint, OpenAIProvider.FLAVOR_MINDS_PASSTHROUGH).stream(
        model="mindshub_air", system="s", messages=[{"role": "user", "content": "news?"}],
        native_web_tools={"web_search"},
    )]
    (event,) = [e for e in events if isinstance(e, StreamWebSources)]
    assert event.cited_urls == ["https://nasa.gov/rover"]
    assert [e.text for e in events if isinstance(e, StreamTextDelta)] == [_ANSWER]


async def test_a_chat_answer_without_annotations_has_no_sources(endpoint):
    endpoint.replies.append(("json", {
        "id": "c1", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
    }))
    response = await _openai(endpoint, OpenAIProvider.FLAVOR_OPENAI_COMPATIBLE_GENERIC).complete(
        model="m", system="s", messages=[{"role": "user", "content": "hi"}],
    )
    assert response.web_sources == ()


# ── the fallback web_search tool (Exa / Brave) ──────────────────────────────


class _Reply:
    def __init__(self, data):
        self.status_code, self._data, self.text = 200, data, json.dumps(data)

    def json(self):
        return self._data


class _Client:
    def __init__(self, data):
        self._data = data

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    async def post(self, *_, **__):
        return _Reply(self._data)

    async def get(self, *_, **__):
        return _Reply(self._data)


async def test_exa_hits_ride_the_outcome_and_the_model_text_is_unchanged(monkeypatch):
    data = {"results": [{"title": "Rover news", "url": "https://nasa.gov/rover", "text": "Sample 30.",
                         "publishedDate": "2026-12-01"}]}
    monkeypatch.setattr(web_tools.httpx, "AsyncClient", lambda **_: _Client(data))
    session = SimpleNamespace(_settings=SimpleNamespace(external_search_provider="exa", exa_api_key="k"))
    outcome = await web_tools.handle_web_search_fallback(session, {"query": "mars rover"})
    assert outcome.ok is True
    assert outcome.content == (
        "Web search results for: 'mars rover' (Exa, 1 hits)\n\n1. **Rover news**\n   https://nasa.gov/rover\n   Sample 30."
    )
    assert outcome.web_sources == StreamWebSources(
        tool_use_id=None, query="mars rover",
        sources=[{"url": "https://nasa.gov/rover", "title": "Rover news", "snippet": "Sample 30.",
                  "published_date": "2026-12-01"}],
    )


async def test_brave_snippets_lose_their_markup(monkeypatch):
    data = {"web": {"results": [{"title": "Rover", "url": "https://nasa.gov/rover",
                                 "description": "the <strong>rover</strong> &amp; more", "page_age": "2026-12-02"}]}}
    monkeypatch.setattr(web_tools.httpx, "AsyncClient", lambda **_: _Client(data))
    session = SimpleNamespace(_settings=SimpleNamespace(external_search_provider="brave", brave_api_key="k"))
    outcome = await web_tools.handle_web_search_fallback(session, {"query": "rover"})
    assert outcome.web_sources.sources[0]["snippet"] == "the rover & more"
    assert "<strong>rover</strong>" in outcome.content


async def test_no_hits_is_no_event(monkeypatch):
    monkeypatch.setattr(web_tools.httpx, "AsyncClient", lambda **_: _Client({"results": []}))
    session = SimpleNamespace(_settings=SimpleNamespace(external_search_provider="exa", exa_api_key="k"))
    outcome = await web_tools.handle_web_search_fallback(session, {"query": "q"})
    assert outcome.web_sources is None


# ── the session: events in order, under the step that searched ──────────────


def _session(tmp_path, responses, *, stream_extra=()):
    """A session whose fake model answers with `responses` in turn; `stream_extra`
    is what the first model call streams before it completes."""
    workspace = MagicMock(base=tmp_path)
    workspace.artifacts_dir = tmp_path / "artifacts"
    workspace.build_anton_md_context.return_value = ""
    llm = make_mock_llm()
    llm.generate_object_code = AsyncMock(return_value=_VerifierVerdict(status="COMPLETE", reason="done"))
    requests: list[str] = []

    def plan_stream(**kwargs):
        requests.append(json.dumps(kwargs.get("messages"), default=str))
        response = responses[len(requests) - 1]
        first = len(requests) == 1

        async def gen():
            if first:
                for event in stream_extra:
                    yield event
            yield StreamComplete(response=response)

        return gen()

    llm.plan_stream = plan_stream
    session = ChatSession(ChatSessionConfig(llm_client=llm, workspace=workspace))
    return session, requests


def _usage():
    return Usage(input_tokens=1, output_tokens=1)


_FOUND = StreamWebSources(
    tool_use_id=None, query="mars rover",
    sources=[{"url": "https://nasa.gov/rover", "title": "Rover news", "snippet": "Sample 30.", "published_date": None}],
)


async def test_a_search_tools_sources_come_under_its_call_and_the_model_reads_only_the_text(tmp_path):
    call = ToolCall(id="tc_search", name="find_pages", input={"query": "mars rover"})
    session, requests = _session(tmp_path, [
        LLMResponse(content="", tool_calls=[call], usage=_usage(), stop_reason="tool_use"),
        LLMResponse(content="Done.", tool_calls=[], usage=_usage(), stop_reason="end_turn"),
    ])

    async def handler(_session, _input):
        return ToolOutcome(content="1. Rover news", ok=True, web_sources=_FOUND)

    session.tool_registry.register_tool(ToolDef(
        name="find_pages", description="d", input_schema={"type": "object"}, handler=handler,
    ))
    try:
        with patch("anton.analytics.send_event"):
            events = [e async for e in session.turn_stream("news?")]
    finally:
        await session.close()
    (found,) = [e for e in events if isinstance(e, StreamWebSources)]
    assert found.tool_use_id == "tc_search" and found.sources == _FOUND.sources
    done = next(e for e in events if isinstance(e, StreamTaskProgress) and e.phase == "tool_done")
    assert events.index(found) < events.index(done)
    assert "1. Rover news" in requests[1] and "nasa.gov" not in requests[1]


async def test_a_providers_native_sources_pass_through_the_turn(tmp_path):
    native = StreamWebSources(tool_use_id="srvtoolu_1", query="q", sources=_FOUND.sources)
    session, requests = _session(
        tmp_path,
        [LLMResponse(content="Answer.", tool_calls=[], usage=_usage(), stop_reason="end_turn")],
        stream_extra=[native, StreamTextDelta(text="Answer.")],
    )
    try:
        with patch("anton.analytics.send_event"):
            events = [e async for e in session.turn_stream("news?")]
    finally:
        await session.close()
    assert native in events
    assert events.index(native) < next(i for i, e in enumerate(events) if isinstance(e, StreamTextDelta))
    assert "nasa.gov" not in "".join(json.dumps(m, default=str) for m in session._history)


async def test_a_turn_without_a_search_has_no_sources_event(tmp_path):
    session, _ = _session(tmp_path, [LLMResponse(content="Hi.", tool_calls=[], usage=_usage(), stop_reason="end_turn")])
    try:
        with patch("anton.analytics.send_event"):
            events = [e async for e in session.turn_stream("hi")]
    finally:
        await session.close()
    assert not any(isinstance(e, StreamWebSources) for e in events)


async def test_a_cells_sources_come_under_the_cell(tmp_path):
    call = ToolCall(id="tc_cell", name="scratchpad", input={"action": "exec", "name": "main", "code": "x = 1"})
    session, _ = _session(tmp_path, [
        LLMResponse(content="", tool_calls=[call], usage=_usage(), stop_reason="tool_use"),
        LLMResponse(content="Done.", tool_calls=[], usage=_usage(), stop_reason="end_turn"),
    ])
    pad = get_runtime_factory(SimpleNamespace(backend="local"))(
        name="main", cells=None, workspace_path=tmp_path,
        coding_provider="anthropic", coding_model="", coding_api_key="", coding_base_url="",
    )
    await pad.start()
    run = pad.execute_streaming

    async def with_sources(*args, **kwargs):
        yield _FOUND
        async for item in run(*args, **kwargs):
            yield item

    pad.execute_streaming = with_sources
    session._scratchpads.get_or_create = AsyncMock(return_value=pad)
    try:
        with patch("anton.analytics.send_event"):
            events = [e async for e in session.turn_stream("news?")]
    finally:
        await pad.close()
        await session.close()
    (found,) = [e for e in events if isinstance(e, StreamWebSources)]
    assert found.tool_use_id == "tc_cell"
    start = next(e for e in events if isinstance(e, StreamTaskProgress) and e.phase == "scratchpad_start")
    done = next(e for e in events if isinstance(e, StreamTaskProgress) and e.phase == "scratchpad_done")
    assert events.index(start) < events.index(found) < events.index(done)


# ── the scratchpad: web_search() reports its sources on the wire ─────────────


def test_the_marker_line_round_trips():
    event = merge_web_sources([_FOUND, StreamWebSources(tool_use_id="x", query=None, sources=_FOUND.sources,
                                                        cited_urls=["https://nasa.gov/rover"])],
                              tool_use_id=None, query="mars rover")
    line = WEB_SOURCES_MARKER + " " + json.dumps(web_sources_wire(event))
    back = _pad_web_sources(line[len(WEB_SOURCES_MARKER):])
    assert back == StreamWebSources(tool_use_id=None, query="mars rover", sources=_FOUND.sources,
                                    cited_urls=["https://nasa.gov/rover"])


def test_a_forged_or_broken_marker_line_is_checked():
    assert _pad_web_sources("not json") is None
    assert _pad_web_sources("[1, 2]") is None
    back = _pad_web_sources(json.dumps({"query": 5, "sources": [{"url": "file:///etc/passwd"},
                                                                {"url": "https://ok.example", "title": 7}]}))
    assert back.sources == [{"url": "https://ok.example", "title": "", "snippet": "", "published_date": None}]


_FAKE_SEARCH = '''
from anton.core.llm.provider import LLMResponse, StreamWebSources, Usage
g = web_search.__globals__
class _P:
    def native_web_tools(self):
        return {"web_search"}
async def _fresh(make, **_):
    return LLMResponse(content="Rover found a sample [nasa.gov].", usage=Usage(), web_sources=(
        StreamWebSources(tool_use_id="srvtoolu_1", query="rover",
                         sources=[{"url": "https://nasa.gov/rover", "title": "Rover news", "snippet": "",
                                   "published_date": None}]),
        StreamWebSources(tool_use_id="srvtoolu_1", query="rover",
                         sources=[{"url": "https://nasa.gov/rover", "title": "Rover news",
                                   "snippet": "Sample 30.", "published_date": None}],
                         cited_urls=["https://nasa.gov/rover"]),
    ))
g["_llm_provider"], g["_with_fresh_provider"] = _P(), _fresh
answer = web_search("latest mars rover news")
print(repr(answer))
'''


async def test_a_pad_web_search_reports_its_sources_and_returns_the_same_text(tmp_path):
    pad = LocalScratchpadRuntime(
        name="web-sources", coding_provider="anthropic", coding_model="claude-test",
        coding_api_key="k", coding_base_url="", workspace_path=tmp_path,
    )
    await pad.start()
    try:
        items = [item async for item in pad.execute_streaming(_FAKE_SEARCH)]
    finally:
        await pad.close()
    cell = items[-1]
    assert isinstance(cell, Cell) and cell.error is None, cell.error
    assert cell.stdout == "'Rover found a sample [nasa.gov].'\n"
    assert WEB_SOURCES_MARKER not in cell.stdout
    (found,) = [item for item in items if isinstance(item, StreamWebSources)]
    assert found == StreamWebSources(
        tool_use_id=None, query="latest mars rover news",
        sources=[{"url": "https://nasa.gov/rover", "title": "Rover news", "snippet": "Sample 30.",
                  "published_date": None}],
        cited_urls=["https://nasa.gov/rover"],
    )


async def test_a_host_that_ignores_the_event_sees_the_same_turn(tmp_path):
    """A host that doesn't know `StreamWebSources` (an older cowork-server's
    formatter, the CLI) skips it; everything else, and the model's history, is
    what the same turn produces when no search reports sources."""
    native = StreamWebSources(tool_use_id="srvtoolu_1", query="q", sources=_FOUND.sources)

    async def run(extra):
        session, requests = _session(
            tmp_path,
            [LLMResponse(content="Answer.", tool_calls=[], usage=_usage(), stop_reason="end_turn")],
            stream_extra=[*extra, StreamTextDelta(text="Answer.")],
        )
        try:
            with patch("anton.analytics.send_event"):
                events = [e async for e in session.turn_stream("news?")]
            return events, requests, json.dumps(session._history, default=str)
        finally:
            await session.close()

    with_sources, requests_with, history_with = await run([native])
    without, requests_without, history_without = await run([])

    def shape(events):
        # Timings (eta_seconds) differ run to run; the rest must not.
        return [(type(e).__name__, getattr(e, "phase", None), getattr(e, "text", None), getattr(e, "id", None),
                 getattr(e, "message", None)) for e in events]

    assert shape(e for e in with_sources if not isinstance(e, StreamWebSources)) == shape(without)
    assert requests_with == requests_without and history_with == history_without


# ── review hardening ─────────────────────────────────────────────────────────


def test_urls_lose_their_user_info_and_text_loses_bidi_controls():
    event = web_sources_event(
        tool_use_id="t", query="mars‮rover",
        sources=[{"url": "https://user:secret@nasa.gov/rover?q=1", "title": "Rov⁦er⁩ news",
                  "snippet": "a‪b"}],
        cited_urls=["https://user@esa.int/mars", "https://nasa.gov/‮x"],
    )
    assert event.sources == [{"url": "https://nasa.gov/rover?q=1", "title": "Rover news", "snippet": "ab",
                              "published_date": None}]
    assert event.query == "marsrover"
    assert event.cited_urls == ["https://esa.int/mars"]


def test_a_non_ascii_url_is_percent_encoded_and_a_long_one_dropped():
    event = web_sources_event(tool_use_id=None, query=None, sources=[
        {"url": "https://example.com/café"}, {"url": "https://example.com/" + "a" * 2000},
    ])
    assert [s["url"] for s in event.sources] == ["https://example.com/caf%C3%A9"]


def _worst(text_char):
    url = "https://example.com/" + "a" * 1000
    return web_sources_event(
        tool_use_id="t" * 300, query=text_char * 5000,
        sources=[{"url": f"{url}{i:04d}", "title": text_char * 5000, "snippet": text_char * 5000,
                  "published_date": text_char * 500} for i in range(50)],
        cited_urls=[f"{url}{i:04d}x" for i in range(100)],
    )


@pytest.mark.parametrize("text_char", ["a", "é", "\U0001f600"])
def test_the_worst_case_event_fits_well_under_a_wire_line(text_char):
    from anton.core.llm.web_sources import MAX_WEB_SOURCES_JSON

    event = _worst(text_char)
    line = json.dumps({"kind": "web_sources", **web_sources_wire(event)})
    assert len(line.encode()) <= MAX_WEB_SOURCES_JSON + 100 < 48 * 1024
    assert len(event.sources) >= 1
    if text_char == "a":
        # Plain text keeps everything the caps allow.
        assert len(event.sources) == MAX_WEB_SOURCES


def test_a_huge_marker_line_is_refused_and_a_capped_one_is_scrubbed_after_the_cut(monkeypatch):
    from anton.core.backends import local

    assert _pad_web_sources(json.dumps({"sources": [{"url": "https://a.example", "title": "x" * 20_000_000}]})) is None
    scrubbed: list[int] = []

    def scrub(text):
        scrubbed.append(len(text))
        return text

    monkeypatch.setattr(local, "scrub_output", scrub)
    line = json.dumps({"query": "q" * 2000, "sources": [
        {"url": f"https://a.example/{i}", "title": "t" * 1000, "snippet": "s" * 1000} for i in range(30)]})
    assert len(line) < 64 * 1024
    back = _pad_web_sources(line)
    assert len(back.sources) == MAX_WEB_SOURCES
    assert max(scrubbed) <= 500  # the cut query; titles and snippets were cut to 300 first
    assert len(scrubbed) <= 1 + MAX_WEB_SOURCES * 5


async def test_a_native_fetch_is_not_the_step_citations_attach_to(endpoint, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", endpoint.url)
    endpoint.replies.append(("json", {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-test",
        "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 20},
        "content": [
            {"type": "server_tool_use", "id": "srvtoolu_search", "name": "web_search", "input": {"query": "rover"}},
            {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_search", "content": _PAGES},
            {"type": "server_tool_use", "id": "srvtoolu_fetch", "name": "web_fetch",
             "input": {"url": "https://nasa.gov/rover"}},
            {"type": "text", "text": _ANSWER, "citations": [_CITATION]},
        ],
    }))
    response = await AnthropicProvider(api_key="k").complete(
        model="claude-test", system="s", messages=[{"role": "user", "content": "news?"}],
        native_web_tools={"web_search", "web_fetch"},
    )
    assert [(e.tool_use_id, e.query) for e in response.web_sources] == [
        ("srvtoolu_search", "rover"), ("srvtoolu_search", "rover"),
    ]


async def test_a_streamed_native_fetch_is_not_the_step_either(endpoint, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", endpoint.url)
    usage = {"input_tokens": 10, "output_tokens": 1}
    endpoint.replies.append(("sse", _sse(
        {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant",
                                              "model": "claude-test", "content": [], "stop_reason": None,
                                              "stop_sequence": None, "usage": usage}},
        {"type": "content_block_start", "index": 0,
         "content_block": {"type": "server_tool_use", "id": "srvtoolu_search", "name": "web_search", "input": {}}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "input_json_delta", "partial_json": '{"query": "rover"}'}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1,
         "content_block": {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_search", "content": _PAGES}},
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2,
         "content_block": {"type": "server_tool_use", "id": "srvtoolu_fetch", "name": "web_fetch", "input": {}}},
        {"type": "content_block_delta", "index": 2,
         "delta": {"type": "input_json_delta", "partial_json": '{"url": "https://nasa.gov/rover"}'}},
        {"type": "content_block_stop", "index": 2},
        {"type": "content_block_start", "index": 3, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 3, "delta": {"type": "citations_delta", "citation": _CITATION}},
        {"type": "content_block_delta", "index": 3, "delta": {"type": "text_delta", "text": _ANSWER}},
        {"type": "content_block_stop", "index": 3},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
         "usage": {"output_tokens": 20}},
        {"type": "message_stop"},
    )))
    events = [e async for e in AnthropicProvider(api_key="k").stream(
        model="claude-test", system="s", messages=[{"role": "user", "content": "news?"}],
        native_web_tools={"web_search", "web_fetch"},
    )]
    assert [e.tool_use_id for e in events if isinstance(e, StreamWebSources)] == ["srvtoolu_search"] * 2
