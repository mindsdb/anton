"""Jev as the completion verifier on MindsHub, with the LLM verifier as fallback.

Jev settles only a confident COMPLETE or WAITING. Everything else, every Jev
failure, and every non-MindsHub (BYOK) route uses the LLM verifier as before.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2 as httpx
import pytest

from tests.conftest import make_mock_llm

from anton.core.llm import jev
from anton.core.llm.openai import OpenAIProvider
from anton.core.llm.provider import LLMResponse, ProviderConnectionInfo, StreamComplete, ToolCall, Usage
from anton.core.session import ChatSession, ChatSessionConfig, _VerifierVerdict, _jev_questions
from anton.core.settings import CoreSettings


@pytest.fixture(autouse=True)
def _verify_single_round_turns(monkeypatch):
    # These tests drive the verifier through single-tool-round turns.
    monkeypatch.setenv("ANTON_VERIFY_MIN_TOOL_ROUNDS", "1")


@pytest.fixture()
def workspace():
    base = Path(__file__).resolve().parents[1] / ".pytest-workspace"
    base.mkdir(parents=True, exist_ok=True)
    return MagicMock(base=base)


def _answer(choice="COMPLETE", p_complete=0.97, status_code=200, body=None):
    payload = body if body is not None else {
        "model": "jev-1.13.0",
        "answers": {
            "status": {"type": "choice", "choice": choice, "confidence": 0.9,
                       "probabilities": {"COMPLETE": p_complete, "WAITING": 0.01,
                                         "INCOMPLETE": 0.01, "STUCK": 0.01}},
            "close_to_done": {"type": "noul", "noul": 0.1},
        },
        "usage": {"input_tokens": 1700, "output_tokens": 0},
    }
    return httpx.Response(status_code, json=payload)


async def _classify(handler, timeout_s=2.0):
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        return await jev.classify(base_url="https://api.example/v1", api_key="k", model="jev-1.13.0",
                                  state={"request": "r", "transcript": "t"}, questions=_jev_questions(),
                                  timeout_s=timeout_s, client=client)


def test_questions_carry_the_production_rubric():
    q = _jev_questions()
    assert list(q["status"]["criteria"]) == ["COMPLETE", "WAITING", "PARTIAL_REFUSAL", "FULL_REFUSAL", "INCOMPLETE", "STUCK"]
    # The criteria are the verifier's own bullets, not a second copy.
    assert q["status"]["criteria"]["STUCK"] in _VerifierVerdict.model_fields["status"].description


def test_questions_refuse_a_rubric_without_all_bullets():
    with pytest.raises(ValueError):
        jev.build_questions("Classify:\n- COMPLETE: done\n- WAITING: asks\n", "rubric", "small")


async def test_classify_reads_the_verdict_and_sends_the_request():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        return _answer("INCOMPLETE", p_complete=0.12)

    result = await _classify(handler)
    assert (result.status, result.p_status, result.p_complete, result.error) == ("INCOMPLETE", 0.01, 0.12, "")
    assert seen == {"url": "https://api.example/v1/decisions", "auth": "Bearer k"}


async def test_classify_accepts_a_refusal():
    result = await _classify(lambda _: _answer(body={"answers": {"status": {
        "choice": "FULL_REFUSAL", "probabilities": {"FULL_REFUSAL": 0.99, "COMPLETE": 0.01},
    }}}))
    assert (result.status, result.p_status, result.error) == ("FULL_REFUSAL", 0.99, "")


@pytest.mark.parametrize(
    "response,error",
    [
        (_answer(status_code=529), "http_529"),
        (_answer(choice="DONE"), "malformed"),
        (_answer(p_complete=1.5), "malformed"),
        (_answer(p_complete=True), "malformed"),
        (_answer(body={"answers": {}}), "malformed"),
    ],
)
async def test_classify_turns_bad_responses_into_an_error_class(response, error):
    result = await _classify(lambda request: response)
    assert (result.status, result.error) == ("", error)


async def test_classify_sends_extra_headers_but_never_lets_them_replace_the_key():
    seen = {}

    def handler(request):
        seen.update(request.headers)
        return _answer()

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await jev.classify(base_url="https://api.example/v1", api_key="k", model="jev-1.13.0",
                           state={"request": "r", "transcript": "t"}, questions=_jev_questions(),
                           timeout_s=2.0, client=client,
                           headers={"Langfuse-Session-Id": "conv", "Authorization": "Bearer other"})
    assert seen["langfuse-session-id"] == "conv"
    assert seen["authorization"] == "Bearer k"


async def test_classify_reports_the_billed_usage():
    result = await _classify(lambda request: _answer())
    assert (result.input_tokens, result.output_tokens) == (1700, 0)


async def test_an_unusable_answer_keeps_its_usage():
    body = {"answers": {}, "usage": {"input_tokens": 1500, "output_tokens": 3}}
    result = await _classify(lambda request: _answer(body=body))
    assert (result.error, result.input_tokens, result.output_tokens) == ("malformed", 1500, 3)


@pytest.mark.parametrize("usage", [None, {}, {"input_tokens": 10}, {"input_tokens": -1, "output_tokens": 0},
                                   {"input_tokens": True, "output_tokens": 0}, "1700"])
async def test_missing_or_malformed_usage_is_reported_as_unknown(usage):
    body = {"model": "jev-1.13.0", "answers": {"status": {
        "choice": "COMPLETE", "probabilities": {"COMPLETE": 0.97, "WAITING": 0.01, "INCOMPLETE": 0.01, "STUCK": 0.01}}}}
    if usage is not None:
        body["usage"] = usage
    result = await _classify(lambda request: _answer(body=body))
    assert result.status == "COMPLETE"
    assert (result.input_tokens, result.output_tokens) == (None, None)


async def test_classify_reports_transport_failures():
    def handler(request):
        raise httpx.ConnectError("refused")

    assert (await _classify(handler)).error == "transport"


async def test_classify_stops_at_its_wall_clock_bound():
    async def handler(request):
        await asyncio.sleep(5)
        return _answer()

    started = time.monotonic()
    result = await _classify(handler, timeout_s=0.2)
    assert result.error == "timeout"
    assert time.monotonic() - started < 2


async def test_current_api_key_prefers_the_live_supplier():
    refreshing = OpenAIProvider(api_key="stale", base_url="https://api.mindshub.ai/v1",
                                api_key_provider=AsyncMock(return_value="fresh"))
    static = OpenAIProvider(api_key="k", base_url="https://api.mindshub.ai/v1")
    try:
        assert await refreshing.current_api_key() == "fresh"
        assert await static.current_api_key() == "k"
    finally:
        await refreshing.aclose()
        await static.aclose()


class _Stream:
    def __init__(self, items):
        self._items = items

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._items:
            raise StopAsyncIteration
        return self._items.pop(0)


def _one_turn(reply="Done: 1."):
    """A turn's model calls: one tool call, then the answer."""
    calls = iter([
        LLMResponse(content="Running.", tool_calls=[ToolCall(id="t1", name="scratchpad", input={"action": "exec", "name": "m", "code": "print(1)"})],
                    usage=Usage(input_tokens=10, output_tokens=5), stop_reason="tool_use"),
        LLMResponse(content=reply, tool_calls=[], usage=Usage(input_tokens=10, output_tokens=5), stop_reason="end_turn"),
    ])
    return lambda **kwargs: _Stream([StreamComplete(response=next(calls))])


def _session(workspace, *, jev_setting="on", base_url="https://api.mindshub.ai/v1", llm_status="COMPLETE", ssl_verify=None,
             coding_provider=None, harness=None, surface=None, scheduled_run=False):
    from anton.core.tools.registry import ToolOutcome

    llm = make_mock_llm()
    llm.generate_object_code = AsyncMock(return_value=_VerifierVerdict(status=llm_status, reason="llm reason"))
    if coding_provider is not None:
        llm.coding_provider = coding_provider
    else:
        llm.coding_provider.export_connection_info = MagicMock(
            return_value=ProviderConnectionInfo(provider="openai", api_key="k", base_url=base_url, ssl_verify=ssl_verify)
        )
        llm.coding_provider.current_api_key = AsyncMock(return_value="k")
    llm.plan_stream = _one_turn()
    session = ChatSession(ChatSessionConfig(
        llm_client=llm, workspace=workspace, session_id="conv-jev", scheduled_run=scheduled_run,
        settings=CoreSettings(verifier_jev=jev_setting), harness=harness, surface=surface,
    ))
    session.tool_registry.dispatch_tool = AsyncMock(return_value=ToolOutcome(content="1", ok=True))
    return session, llm


async def _run(session, jev_result=None):
    classify = AsyncMock(return_value=jev_result)
    with patch("anton.core.llm.jev.classify", new=classify), patch("anton.analytics.send_event") as send:
        async for _ in session.turn_stream("run it"):
            pass
    await session.close()
    return send.call_args.kwargs, classify


def _jev(status, p, p_complete=None):
    return jev.JevVerdict(status=status, p_status=p, p_complete=p if p_complete is None else p_complete, ms=700)


def test_on_by_default():
    assert CoreSettings().verifier_jev == "on"


@pytest.mark.parametrize("reply", [
    "Please confirm, and I’ll send it.",
    "I’m ready to post this exact message to #paul-testing in Slack. Please confirm, and I’ll send it.",
])
@pytest.mark.parametrize("scheduled, verdict, expected", [
    (True, "WAITING", ["question_unanswered"]),
    (True, "COMPLETE", []),
    (True, "INCOMPLETE", []),
    (True, None, []),
    (False, "WAITING", []),
])
async def test_plain_reply_before_any_tool_calls(workspace, scheduled, verdict, expected, reply):
    from anton.core.llm.provider import StreamTurnEnded

    session, llm = _session(workspace, jev_setting="off", scheduled_run=scheduled)
    session._verify_min_tool_rounds = 2
    llm.plan_stream = lambda **kwargs: _Stream([StreamComplete(response=LLMResponse(
        content=reply, tool_calls=[], usage=Usage(input_tokens=10, output_tokens=5), stop_reason="end_turn",
    ))])
    if verdict:
        llm.generate_object_code.return_value = _VerifierVerdict(status=verdict, reason="test")
    else:
        llm.generate_object_code.side_effect = ValueError("no verdict")
    try:
        endings = [event.ended_by async for event in session.turn_stream("Post the update")
                   if isinstance(event, StreamTurnEnded)]
        assert endings == expected
        assert llm.generate_object_code.call_count == int(scheduled)
        assert session._history[-1]["content"] == reply
        if expected:
            reply = "The update has been posted."
            llm.generate_object_code.return_value = _VerifierVerdict(status="COMPLETE", reason="posted")
            follow_up = [event async for event in session.turn_stream("Yes, send it.")]
            assert not any(isinstance(event, StreamTurnEnded) for event in follow_up)
            assert session._history[-1]["content"] == reply
    finally:
        await session.close()


@pytest.mark.parametrize("backend", ["jev", "llm"])
@pytest.mark.parametrize("with_tools", [True, False])
@pytest.mark.parametrize("status, expected", [
    ("FULL_REFUSAL", "task_refused"),
    ("PARTIAL_REFUSAL", "partial_refusal"),
    ("WAITING", "question_unanswered"),
])
async def test_scheduled_terminal_verdict(workspace, backend, with_tools, status, expected):
    from anton.core.llm.provider import StreamTurnEnded

    session, llm = _session(workspace, scheduled_run=True, llm_status=status)
    reply = {
        "FULL_REFUSAL": "I cannot post as someone else.",
        "PARTIAL_REFUSAL": "I saved the draft, but I cannot post as someone else.",
        "WAITING": "Please confirm before I post.",
    }[status]
    if with_tools:
        session._verify_min_tool_rounds = 1
        llm.plan_stream = _one_turn(reply)
    else:
        session._verify_min_tool_rounds = 2
        llm.plan_stream = lambda **kwargs: _Stream([StreamComplete(response=LLMResponse(
            content=reply, tool_calls=[], usage=Usage(input_tokens=10, output_tokens=5), stop_reason="end_turn",
        ))])
    decision = _jev(status, 0.97) if backend == "jev" else jev.JevVerdict(error="timeout")
    try:
        with patch("anton.core.llm.jev.classify", new=AsyncMock(return_value=decision)):
            endings = [event.ended_by async for event in session.turn_stream("Post the update")
                       if isinstance(event, StreamTurnEnded)]
        assert endings == [expected]
        assert llm.generate_object_code.call_count == int(backend == "llm" or status != "WAITING")
    finally:
        await session.close()


@pytest.mark.parametrize("status", ["COMPLETE", "WAITING"])
async def test_a_confident_jev_verdict_skips_the_llm(workspace, status):
    session, llm = _session(workspace)
    event, _ = await _run(session, _jev(status, 0.97))
    llm.generate_object_code.assert_not_called()
    assert event["ended_by"] == "completed"
    assert (event["jev_checks"], event["jev_decided"], event["jev_last_status"]) == ("1", "1", status)


@pytest.mark.parametrize(
    "result",
    [
        _jev("FULL_REFUSAL", 0.99),
        _jev("PARTIAL_REFUSAL", 0.99),
        _jev("COMPLETE", 0.6),  # below the threshold
        _jev("INCOMPLETE", 0.95, p_complete=0.02),  # needs the LLM's reason
        _jev("STUCK", 0.95, p_complete=0.01),
        jev.JevVerdict(error="timeout", ms=2000),
    ],
)
async def test_everything_else_falls_back_to_the_llm(workspace, result):
    session, llm = _session(workspace)
    event, _ = await _run(session, result)
    llm.generate_object_code.assert_called_once()  # the LLM verdict (COMPLETE) decided
    assert event["ended_by"] == "completed"
    assert (event["jev_checks"], event["jev_decided"]) == ("1", "0")


async def test_the_turn_records_jev_usage_apart_from_the_coding_model(workspace):
    session, _ = _session(workspace)
    event, _ = await _run(session, jev.JevVerdict(status="COMPLETE", p_status=0.97, p_complete=0.97,
                                                  input_tokens=1700, output_tokens=2))
    assert (event["jev_input_tokens"], event["jev_output_tokens"], event["jev_checks_without_usage"]) == ("1700", "2", "0")


async def test_a_check_without_usage_is_counted_not_assumed_free(workspace):
    session, _ = _session(workspace)
    event, _ = await _run(session, jev.JevVerdict(error="timeout", ms=2000))
    assert (event["jev_input_tokens"], event["jev_checks_without_usage"]) == ("0", "1")


async def test_a_fallback_records_when_jev_and_the_llm_disagree(workspace):
    session, llm = _session(workspace)
    event, _ = await _run(session, _jev("INCOMPLETE", 0.9, p_complete=0.05))
    assert (event["jev_disagreements"], event["jev_errors"]) == ("1", "0")


@pytest.mark.parametrize("base_url", ["https://api.openai.com/v1", "https://mindshub.ai.attacker.example/v1", None])
async def test_byok_and_other_routes_never_ask_jev(workspace, base_url):
    session, llm = _session(workspace, base_url=base_url)
    event, classify = await _run(session, _jev("COMPLETE", 0.99))
    classify.assert_not_called()
    llm.generate_object_code.assert_called_once()
    assert "jev_checks" not in event


async def test_the_off_switch_restores_the_llm_verifier(workspace):
    session, llm = _session(workspace, jev_setting="off")
    event, classify = await _run(session, _jev("COMPLETE", 0.99))
    classify.assert_not_called()
    llm.generate_object_code.assert_called_once()
    assert "jev_checks" not in event


async def test_a_refusal_stops_jev_for_the_rest_of_the_session(workspace):
    """MindsHub refuses Jev to an organization with zero data retention on:
    one refused check, then the LLM verifier alone, without asking again."""
    session, llm = _session(workspace)
    refused = jev.JevVerdict(error="http_403", ms=40)
    classify = AsyncMock(return_value=refused)
    with patch("anton.core.llm.jev.classify", new=classify), patch("anton.analytics.send_event"):
        for _turn in range(2):
            llm.plan_stream = _one_turn()
            async for _ in session.turn_stream("run it"):
                pass
    await session.close()

    classify.assert_awaited_once()
    assert llm.generate_object_code.await_count == 2
    # The refused session's client is closed, not left idle.
    assert session._jev_http is None


@pytest.mark.parametrize("error", ["http_402", "http_500", "timeout"])
async def test_other_failures_keep_asking_jev(workspace, error):
    session, _ = _session(workspace)
    await _run(session, jev.JevVerdict(error=error, ms=40))

    assert session._jev_enabled


async def test_a_credentials_failure_falls_back(workspace):
    session, llm = _session(workspace)
    llm.coding_provider.current_api_key = AsyncMock(side_effect=RuntimeError("vault down"))
    event, _ = await _run(session, _jev("COMPLETE", 0.99))
    llm.generate_object_code.assert_called_once()
    assert (event["jev_errors"], event["jev_last_status"]) == ("1", "credentials")


async def test_a_jev_verdict_leaves_the_llm_latch_counters_alone(workspace):
    session, llm = _session(workspace)
    session._verifier_latch.no_verdict_failures = 1
    await _run(session, _jev("COMPLETE", 0.99))
    assert session._verifier_latch.no_verdict_failures == 1


async def test_the_llm_re_probe_is_never_skipped_by_jev(workspace):
    # A latched session re-probing the LLM must get an LLM verdict, or the latch never clears.
    session, llm = _session(workspace)
    session._verifier_latch.latched = True
    session._verifier_latch.reason = session._verifier_latch.last_no_verdict = "hard"
    session._verifier_latch.skips = 9  # the next check is the re-probe
    event, classify = await _run(session, _jev("COMPLETE", 0.99))
    classify.assert_not_called()
    llm.generate_object_code.assert_called_once()
    assert session._verifier_latch.latched is False


async def test_the_client_follows_ssl_verify_and_is_reused(workspace):
    session, llm = _session(workspace, ssl_verify=False)
    client = MagicMock(aclose=AsyncMock())
    with patch("anton.core.session.httpx.AsyncClient", return_value=client) as make_client:
        event, classify = await _run(session, _jev("COMPLETE", 0.99))
    make_client.assert_called_once()
    assert make_client.call_args.kwargs["verify"] is False
    assert classify.call_args.kwargs["client"] is client
    client.aclose.assert_awaited_once()


async def test_the_check_is_traced_like_the_llm_verifier_it_replaces(workspace):
    # The gateway files a call with no Langfuse headers as direct-API use, so the
    # check must carry the same turn identity the provider's own calls carry.
    provider = OpenAIProvider(api_key="k", base_url="https://api.mindshub.ai/v1")
    # As LLMClient labels a coding provider no other role shares: the check runs on
    # Jev, not the coding model, so it must not inherit that label.
    provider.trace_role = "coding"
    session, _ = _session(workspace, coding_provider=provider, harness="anton", surface="desktop")
    seen = {}

    def handler(request):
        seen.update(request.headers)
        return _answer("COMPLETE", p_complete=0.97)

    real_client = httpx.AsyncClient
    try:
        with patch("anton.core.session.httpx.AsyncClient",
                   side_effect=lambda **kwargs: real_client(transport=httpx.MockTransport(handler))), \
                patch("anton.analytics.send_event") as send:
            async for _ in session.turn_stream("run it"):
                pass
        await session.close()
    finally:
        await provider.aclose()

    assert send.call_args.kwargs["jev_decided"] == "1"
    metadata = json.loads(seen["langfuse-metadata"])
    # Joinable to the conversation without being one of its calls: a refused check
    # would otherwise mark a conversation failed that the turn recovered.
    assert "langfuse-session-id" not in seen
    assert metadata["conversation_id"] == "conv-jev"
    assert (metadata["harness"], metadata["surface"], metadata["turn_id"]) == ("anton", "desktop", 1)
    assert metadata["role"] == "decision"
    assert seen["langfuse-tags"] == "anton,surface:desktop"
    # Its answer decides the turn, so it is not a background probe hidden from the user.
    assert "x-minds-request-kind" not in seen


async def test_a_clean_reply_still_needs_jev_to_clear_the_configured_threshold(workspace):
    """A clean reply does not lower the Jev threshold: below it, the LLM verifier decides."""
    session, llm = _session(workspace)
    calls = iter([
        LLMResponse(content="Running.", tool_calls=[ToolCall(id="t1", name="scratchpad", input={"action": "exec", "name": "m", "code": "print(1)"})],
                    usage=Usage(input_tokens=10, output_tokens=5), stop_reason="tool_use"),
        LLMResponse(content="The script ran and printed 1, which is the value you asked for.", tool_calls=[],
                    usage=Usage(input_tokens=10, output_tokens=5), stop_reason="end_turn"),
    ])
    llm.plan_stream = lambda **kwargs: _Stream([StreamComplete(response=next(calls))])

    event, _ = await _run(session, _jev("COMPLETE", 0.7))

    llm.generate_object_code.assert_called_once()
    assert (event["jev_checks"], event["jev_decided"]) == ("1", "0")


async def test_a_turn_whose_page_verified_still_gets_its_completion_check(workspace, monkeypatch):
    """A verified page does not prove the rest of the request was done, so the check still runs."""
    from anton.core.tools.registry import ToolOutcome

    monkeypatch.delenv("ANTON_VERIFY_MIN_TOOL_ROUNDS")
    session, llm = _session(workspace)
    page = json.dumps({"status": "generated", "verified_in_browser": True})
    session.tool_registry.dispatch_tool = AsyncMock(return_value=ToolOutcome(content=page, ok=True))
    calls = iter([
        LLMResponse(content="Building.", tool_calls=[ToolCall(id="t1", name="generate_artifact", input={"task": "page"})],
                    usage=Usage(input_tokens=10, output_tokens=5), stop_reason="tool_use"),
        LLMResponse(content="The page is built and opened in the browser without a problem.", tool_calls=[],
                    usage=Usage(input_tokens=10, output_tokens=5), stop_reason="end_turn"),
    ])
    llm.plan_stream = lambda **kwargs: _Stream([StreamComplete(response=next(calls))])

    event, classify = await _run(session, _jev("COMPLETE", 0.97))

    classify.assert_awaited_once()
    assert event["verification_skipped"] == "false"


async def test_a_skill_then_a_page_is_not_a_single_action_turn(workspace, monkeypatch):
    """Recalling a skill and building a page still gets its completion check at the default threshold."""
    from anton.core.tools.registry import ToolOutcome

    monkeypatch.delenv("ANTON_VERIFY_MIN_TOOL_ROUNDS")
    session, llm = _session(workspace)
    page = json.dumps({"status": "generated", "verified_in_browser": True})
    session.tool_registry.dispatch_tool = AsyncMock(return_value=ToolOutcome(content=page, ok=True))
    calls = iter([
        LLMResponse(content="Recalling.", tool_calls=[ToolCall(id="t0", name="recall_skill", input={"label": "build-html-dashboard"})],
                    usage=Usage(input_tokens=10, output_tokens=5), stop_reason="tool_use"),
        LLMResponse(content="Building.", tool_calls=[ToolCall(id="t1", name="generate_artifact", input={"task": "page"})],
                    usage=Usage(input_tokens=10, output_tokens=5), stop_reason="tool_use"),
        LLMResponse(content="The page is built and opened in the browser without a problem.", tool_calls=[],
                    usage=Usage(input_tokens=10, output_tokens=5), stop_reason="end_turn"),
    ])
    llm.plan_stream = lambda **kwargs: _Stream([StreamComplete(response=next(calls))])

    event, classify = await _run(session, _jev("COMPLETE", 0.97))

    classify.assert_awaited_once()
    assert event["verification_skipped"] == "false"


async def test_a_page_turn_stays_off_the_fast_path_after_a_message_added_mid_turn(workspace, monkeypatch):
    """The page flag carries past the round taken for text the user adds, so the check still runs."""
    from anton.core.tools.registry import ToolOutcome

    monkeypatch.delenv("ANTON_VERIFY_MIN_TOOL_ROUNDS")
    session, llm = _session(workspace)
    page = json.dumps({"status": "generated", "verified_in_browser": True})
    session.tool_registry.dispatch_tool = AsyncMock(return_value=ToolOutcome(content=page, ok=True))

    def _answer_while_the_user_adds():
        assert session.add_user_input("a1", "also make the title bigger")
        return LLMResponse(content="The page is built and opened in the browser without a problem.", tool_calls=[],
                           usage=Usage(input_tokens=10, output_tokens=5), stop_reason="end_turn")

    calls = iter([
        lambda: LLMResponse(content="Recalling.", tool_calls=[ToolCall(id="t0", name="recall_skill", input={"label": "build-html-dashboard"})],
                            usage=Usage(input_tokens=10, output_tokens=5), stop_reason="tool_use"),
        lambda: LLMResponse(content="Building.", tool_calls=[ToolCall(id="t1", name="generate_artifact", input={"task": "page"})],
                            usage=Usage(input_tokens=10, output_tokens=5), stop_reason="tool_use"),
        _answer_while_the_user_adds,
        lambda: LLMResponse(content="The page is built, the title is bigger, and it opened in the browser without a problem.",
                            tool_calls=[], usage=Usage(input_tokens=10, output_tokens=5), stop_reason="end_turn"),
    ])
    llm.plan_stream = lambda **kwargs: _Stream([StreamComplete(response=next(calls)())])

    event, classify = await _run(session, _jev("COMPLETE", 0.97))

    classify.assert_awaited_once()
    assert event["verification_skipped"] == "false"


@pytest.mark.parametrize("decision", ["verifier", "bulk"])
async def test_observer_receives_each_successful_decision_http_reply_once(decision):
    from anton.core.llm.call_usage import observe_usage

    records = []
    responses = iter([_answer(), _answer(status_code=503), _answer(body={"usage": {"input_tokens": 5, "output_tokens": 0}})])
    args = dict(base_url="https://api.mindshub.ai/v1", api_key="local-test", model="jev-1.13.0",
                state={}, questions=_jev_questions(), timeout_s=2.0)
    ask = jev.classify if decision == "verifier" else jev.decide
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: next(responses))) as client:
        with observe_usage(records.append):
            for _ in range(3):
                await ask(client=client, **args)
    (record,) = records
    assert (record.model, record.provider, record.input_tokens, record.output_tokens) == ("jev", "mindshub", 1700, 0)
    assert record.gateway_session_id is None

@pytest.mark.parametrize("kind", ["verifier", "decision"])
@pytest.mark.parametrize("payer", ["mindshub", "openai-compatible"])
async def test_explicit_payer_on_private_decision_endpoint(kind, payer):
    from anton.core.llm.call_usage import observe_usage

    records = []
    def retain_then_fail(record):
        records.append(record)
        raise RuntimeError("host callback unavailable")

    args = dict(base_url="https://private.example/v1", api_key="test", model="own-model", usage_provider=payer,
                state={}, questions=_jev_questions(), timeout_s=2.0)
    ask = jev.classify if kind == "verifier" else jev.decide
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: _answer())) as client:
        with observe_usage(retain_then_fail):
            result = await ask(client=client, **args)
    assert not result.error
    (record,) = records
    assert record.provider == payer
    assert record.model == ("jev" if payer == "mindshub" else "own-model")
