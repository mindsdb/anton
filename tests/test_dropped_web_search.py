"""The gateway can serve a request without the web tools it asked for.

It says so on ``X-MindsHub-Dropped-Params``. The session then tells the model,
so an answer from memory is never passed off as a search."""
from __future__ import annotations

import json

import httpx2 as httpx
import openai
import pytest

from anton.core.llm.openai import OpenAIProvider
from anton.core.llm.prompts import WEB_SEARCH_DROPPED_NOTE
from anton.core.llm.provider import LLMResponse, StreamComplete, StreamTextDelta, StreamWebToolsDropped
from tests.test_curated_errors import _session

_SEARCH = "tools.web_search.unavailable"
_FETCH = "tools.fetch.unavailable"


def _provider(dropped: str | None, *, flavor: str = OpenAIProvider.FLAVOR_MINDS_PASSTHROUGH) -> OpenAIProvider:
    """A provider on the real SDK, against a gateway that answers with ``dropped``."""

    def answer(request: httpx.Request) -> httpx.Response:
        headers = {"X-MindsHub-Dropped-Params": dropped} if dropped else {}
        base = {"id": "c", "created": 0, "model": "m"}
        if json.loads(request.content).get("stream"):
            chunk = {**base, "object": "chat.completion.chunk",
                     "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": "stop"}]}
            return httpx.Response(200, headers={**headers, "content-type": "text/event-stream"},
                                  text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")
        return httpx.Response(200, headers=headers, json={
            **base, "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        })

    provider = OpenAIProvider(api_key="k", base_url="https://api.mindshub.ai/v1", flavor=flavor)
    provider._client = openai.AsyncOpenAI(
        api_key="k", base_url="https://api.mindshub.ai/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(answer)),
    )
    return provider


_CASES = pytest.mark.parametrize(("dropped", "expected"), [
    (f"temperature,{_SEARCH},{_FETCH}", {"web_search", "web_fetch"}),
    (_SEARCH, {"web_search"}),
    ("temperature", set()),
    (None, set()),
])
_CALL = {"model": "m", "system": "s", "messages": [{"role": "user", "content": "news?"}]}


@_CASES
async def test_complete_reports_the_web_tools_the_gateway_dropped(dropped, expected):
    response = await _provider(dropped).complete(**_CALL, native_web_tools={"web_search", "web_fetch"})
    assert response.content == "hi"
    assert response.dropped_web_tools == expected


@_CASES
async def test_stream_reports_dropped_web_tools_before_any_output(dropped, expected):
    events = [e async for e in _provider(dropped).stream(**_CALL, native_web_tools={"web_search", "web_fetch"})]
    reported = [e for e in events if isinstance(e, StreamWebToolsDropped)]
    if expected:
        assert events[0] == StreamWebToolsDropped(tools=frozenset(expected)) and len(reported) == 1
    else:
        assert reported == []
    assert events[-1].response.content == "hi"


async def test_a_call_that_offered_no_web_tools_reports_nothing():
    provider = _provider(_SEARCH)
    assert (await provider.complete(**_CALL)).dropped_web_tools == frozenset()
    assert not [e async for e in provider.stream(**_CALL) if isinstance(e, StreamWebToolsDropped)]


def _planning(session, *drops: set[str]) -> list[dict]:
    """Script one ``plan_stream`` per entry of ``drops``; returns each call's kwargs."""
    calls: list[dict] = []
    script = iter(drops)

    async def plan_stream(**kwargs):
        calls.append(kwargs)
        dropped = next(script)
        if dropped:
            yield StreamWebToolsDropped(tools=frozenset(dropped))
        yield StreamTextDelta(text=f"answer {len(calls)}")
        yield StreamComplete(response=LLMResponse(content=f"answer {len(calls)}"))

    session._llm.plan_stream = plan_stream
    return calls


async def _texts(session, **kwargs) -> list[str]:
    events = [e async for e in session.plan_stream_with_recovery(system="sys", **kwargs)]
    assert not any(isinstance(e, StreamWebToolsDropped) for e in events)
    return [e.text for e in events if isinstance(e, StreamTextDelta)]


async def test_a_drop_restarts_the_call_once_with_the_note():
    session = _session()
    session._native_web_tools = {"web_search", "web_fetch"}
    calls = _planning(session, {"web_search"}, {"web_search"}, {"web_search"}, set(), set())

    # The answer written without the note never reaches the user.
    assert await _texts(session) == ["answer 2"]
    assert [c["system"] for c in calls] == ["sys", "sys" + WEB_SEARCH_DROPPED_NOTE]
    # Still dropped: the note is already there, so nothing restarts.
    assert await _texts(session) == ["answer 3"]
    assert calls[2]["system"].endswith(WEB_SEARCH_DROPPED_NOTE)
    # Search ran again on the fourth call, so the fifth has no note.
    assert await _texts(session) == ["answer 4"]
    assert await _texts(session) == ["answer 5"]
    assert calls[4]["system"] == "sys"
    assert all(c["native_web_tools"] == {"web_search", "web_fetch"} for c in calls)


async def test_a_dropped_fetch_alone_changes_nothing():
    """The scratchpad can still fetch a page."""
    session = _session()
    session._native_web_tools = {"web_search", "web_fetch"}
    calls = _planning(session, {"web_fetch"})
    assert await _texts(session) == ["answer 1"]
    assert calls[0]["system"] == "sys"


async def test_a_call_without_web_tools_keeps_what_the_last_one_learned():
    session = _session()
    session._native_web_tools = {"web_search"}
    session._web_search_dropped = True
    calls = _planning(session, set())
    assert await _texts(session, allow_native_web_tools=False) == ["answer 1"]
    assert calls[0]["system"] == "sys"
    assert session._web_search_dropped is True


async def test_a_new_turn_asks_for_search_again():
    session = _session()
    session._web_search_dropped = True
    seen: list[bool] = []

    async def answer(_user_msg):
        seen.append(session._web_search_dropped)
        yield StreamTextDelta(text="hi")

    session._stream_and_handle_tools = answer
    _ = [e async for e in session.turn_stream("news?")]
    assert seen and not any(seen)
