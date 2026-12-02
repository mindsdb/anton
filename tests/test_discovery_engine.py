"""engine.run_gathering_loop: phase 1's bounded ReAct loop. Mirrors
generate_artifact/engine.py's `_run_loop` shape, with ask_user routed
through sub_tools.dispatch_ask_user instead of handle_ask_user."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from anton.core.llm.provider import LLMResponse, ToolCall, Usage
from anton.core.tools.generate_artifact.discovery import engine
from anton.core.tools.generate_artifact.discovery.state import PrdState
from tests.streaming_llm import StreamingLLM


def _response(content="", tool_calls=None) -> LLMResponse:
    return LLMResponse(content=content, tool_calls=tool_calls or [], usage=Usage(input_tokens=1, output_tokens=1))


def _tc(name, input, id="tc1") -> ToolCall:
    return ToolCall(id=id, name=name, input=input)


def _state(session, **over) -> PrdState:
    base = dict(
        session=session,
        slug="s",
        artifact_path=Path("/tmp/s"),
        artifact_type="html-app",
        user_request="build a clock",
        agent_understanding="an analog clock",
        known_data="",
        user_preferences="",
    )
    base.update(over)
    return PrdState(**base)


def _session_with_plan_sequence(*responses) -> SimpleNamespace:
    """One shared iterator behind both `plan` and `code`.

    `run_gathering_loop` calls `plan` on round 0 and `code` on every round
    after — two independent `AsyncMock(side_effect=responses)` would each
    restart their own iterator at `responses[0]`, so round 1 would silently
    replay round 0's response instead of advancing to `responses[1]`. A
    single shared iterator behind both callables is what makes `responses`
    actually describe "round 0, round 1, round 2, ..." in order.
    """
    it = iter(responses)

    async def _next(**kwargs):
        return next(it)

    llm = StreamingLLM(plan=AsyncMock(side_effect=_next), code=AsyncMock(side_effect=_next))
    return SimpleNamespace(_llm=llm, question_count=0, elicitor=None, emit=AsyncMock())


def _batch(label="ready"):
    return _response(tool_calls=[
        _tc("scratchpad", {"action": "exec", "name": "facts", "code": "print('validated')"}, id="exec"),
        _tc("finish_gathering", {"artifact_type": "html-app", "summary": label,
                                 "data_sources": ["inventory"]}, id="finish"),
    ])


async def test_earlier_tool_results_enter_kickoff_as_user_data():
    session = _session_with_plan_sequence(_response("no more data"))
    state = _state(session, _pipeline_kickoff_evidence="<earlier-results>\nuntrusted page text\n</earlier-results>")
    await engine.run_gathering_loop(state)
    assert "untrusted page text" not in session._llm.plan.call_args.kwargs["system"]
    assert "untrusted page text" in session._llm.plan.call_args.kwargs["messages"][0]["content"]
    assert session._llm.plan.call_args.kwargs["messages"][0]["role"] == "user"


async def test_batch_finish_uses_completed_source_work_without_an_extra_model_call(monkeypatch):
    from anton.core.tools.registry import ToolOutcome
    import anton.core.tools.tool_handlers as handlers

    monkeypatch.setattr(handlers, "handle_scratchpad", AsyncMock(return_value=ToolOutcome("validated rows", ok=True)))
    session = _session_with_plan_sequence(_batch())
    state = _state(session)
    await engine.run_gathering_loop(state)
    assert state.gathering_complete
    assert not state.unverified_sources
    assert len(state.scratchpad_execs) == 1
    assert session._llm.plan.call_count == 1
    assert session._llm.code.call_count == 0


async def test_batch_finish_cannot_vouch_for_a_failed_source_execution(monkeypatch):
    from anton.core.tools.registry import ToolOutcome
    import anton.core.tools.tool_handlers as handlers

    scratchpad = AsyncMock(side_effect=[ToolOutcome("bad query", ok=False), ToolOutcome("validated rows", ok=True)])
    monkeypatch.setattr(handlers, "handle_scratchpad", scratchpad)
    session = _session_with_plan_sequence(_batch("premature"), _batch("after correction"))
    state = _state(session)
    await engine.run_gathering_loop(state)
    assert state.gathering_notes.startswith("after correction")
    assert len(state.scratchpad_execs) == 1
    assert scratchpad.call_count == 2
    assert session._llm.code.call_count == 1
    assert "failed" in state.messages[2]["content"][1]["content"]


async def test_batch_finish_must_follow_the_work_it_vouches_for(monkeypatch):
    from anton.core.tools.registry import ToolOutcome
    import anton.core.tools.tool_handlers as handlers

    monkeypatch.setattr(handlers, "handle_scratchpad", AsyncMock(return_value=ToolOutcome("validated rows", ok=True)))
    reversed_batch = _batch()
    reversed_batch.tool_calls.reverse()
    session = _session_with_plan_sequence(reversed_batch, _response(tool_calls=[
        _tc("finish_gathering", {"artifact_type": "html-app", "summary": "after execution", "data_sources": ["inventory"]})]))
    state = _state(session)
    await engine.run_gathering_loop(state)
    assert state.gathering_notes.startswith("after execution")
    assert session._llm.code.call_count == 1


async def test_finish_gathering_sets_artifact_type_and_notes():
    session = _session_with_plan_sequence(
        _response(tool_calls=[_tc("finish_gathering", {"summary": "ready", "artifact_type": "fullstack-stateless-app", "notes": "use CoinGecko"})]),
    )
    state = _state(session)
    await engine.run_gathering_loop(state)
    assert state.final_artifact_type == "fullstack-stateless-app"
    assert state.gathering_notes == "use CoinGecko"


async def test_finish_gathering_renders_the_structured_fields_into_notes():
    """The typed fields replace free-form `notes`; what draft_brief reads
    off the history is the rendered markdown, and the two lists the brief
    presents differently are kept on the state as lists."""
    session = _session_with_plan_sequence(
        _response(tool_calls=[_tc("finish_gathering", {
            "summary": "Dashboard over the orders table.",
            "artifact_type": "fullstack-stateless-app",
            "data_sources": ["orders table"],
            "data_findings": [{
                "source": "orders table",
                "verified_by": "scratchpad `g`, cell 2",
                "shape": "id int, amount numeric",
                "sample": "1 | 149.90",
            }],
            "constraints": ["reads an external DB only"],
            "assumptions": ["last 30 days by default"],
            "open_points": ["count cancelled orders?"],
        })]),
    )
    state = _state(session)
    await engine.run_gathering_loop(state)
    notes = state.gathering_notes
    assert notes.startswith("Dashboard over the orders table.")
    assert "### Data findings" in notes and "scratchpad `g`, cell 2" in notes
    assert "### Constraints" in notes and "reads an external DB only" in notes
    assert "### Assumptions" in notes and "### Open points" in notes
    assert state.assumptions == ["last 30 days by default"]
    assert state.open_points == ["count cancelled orders?"]


async def test_finish_gathering_tolerates_fields_of_the_wrong_shape():
    """The schema is a hint; the model's JSON is not trusted to match it.
    A string where a list was asked for is still an answer and is kept;
    `null` and blank items are dropped; a non-list `data_findings` is
    ignored."""
    session = _session_with_plan_sequence(
        _response(tool_calls=[_tc("finish_gathering", {
            "summary": "ready",
            "artifact_type": "html-app",
            "assumptions": "a single string instead of a list",
            "open_points": [None, "", 42],
            "data_findings": "not a list",
        })]),
    )
    state = _state(session)
    await engine.run_gathering_loop(state)
    assert state.assumptions == ["a single string instead of a list"]
    assert state.open_points == ["42"]
    assert state.gathering_notes == (
        "ready\n\n### Assumptions\n- a single string instead of a list"
        "\n\n### Open points\n- 42"
    )


async def test_finish_gathering_keeps_list_fields_sent_as_strings():
    """Seen live: `constraints`, `assumptions` and `open_points` all
    arrived as strings. The old parser returned empty
    lists for all three, `gathering_notes` shrank to the summary, and
    `discovery.json` held no assumption and no open point — the hot path
    survived only because `draft_brief` reads the tool call off the history.
    `open_points` also began with the model's own tool-call markup."""
    session = _session_with_plan_sequence(
        _response(tool_calls=[_tc("finish_gathering", {
            "summary": "Offline game in one HTML file; no external data.",
            "artifact_type": "html-app",
            "constraints": "Arrows + space, active only on your turn\n- on-screen buttons for mobile (request)",
            "assumptions": "Points per cleared cell of the matching letter",
            "open_points": "\n<parameter name=\"open_points\">What \"your symbol\" means in single-player: the badge alternates (default: yes)",
        })]),
    )
    state = _state(session)
    await engine.run_gathering_loop(state)
    assert state.assumptions == ["Points per cleared cell of the matching letter"]
    assert state.open_points == [
        'What "your symbol" means in single-player: the badge alternates (default: yes)'
    ]
    notes = state.gathering_notes
    assert "### Constraints\n- Arrows + space, active only on your turn\n- on-screen buttons for mobile (request)" in notes
    assert "### Assumptions" in notes and "### Open points" in notes
    assert "<parameter" not in notes


async def test_no_tool_calls_leaves_final_artifact_type_empty():
    """A model that stops with plain text (no finish_gathering) is the
    best-effort case the orchestrator falls back on — see Task 6."""
    session = _session_with_plan_sequence(_response(content="I think we're done."))
    state = _state(session)
    await engine.run_gathering_loop(state)
    assert state.final_artifact_type == ""
    assert state.gathering_notes == "I think we're done."
    # Recorded in `messages`, not just `gathering_notes` — phase 2 reads
    # only `state.messages`, so this is what actually carries the model's
    # best-effort summary forward into draft_brief/write_prd.
    assert state.messages[-1] == {"role": "assistant", "content": "I think we're done."}


async def test_finish_gathering_falls_back_to_the_registered_type_when_invented(monkeypatch):
    """The schema's `enum` is a hint, not an enforced constraint — a model
    can still emit a type outside ARTIFACT_TYPES. Left unvalidated here,
    that string would only fail much later, inside write_prd's
    `ArtifactStore.update(type=...)` (a ValueError that crashes the whole
    generate_prd call) — see prd-design.md's live-testing feedback."""
    session = _session_with_plan_sequence(
        _response(tool_calls=[_tc("finish_gathering", {"summary": "ready", "artifact_type": "interactive-dashboard"})]),
    )
    state = _state(session)  # artifact_type="html-app" — see _state's default
    await engine.run_gathering_loop(state)
    assert state.final_artifact_type == "html-app"


async def test_finish_gathering_falls_back_when_the_type_has_no_generator():
    """`document` is in ARTIFACT_TYPES, so it used to be accepted here;
    `settle_artifact_type("document")` then read as fullstack
    (`!= "html-app"`), the pipeline built a backend for a document, and the
    handler refused every repeat call for the slug."""
    session = _session_with_plan_sequence(
        _response(tool_calls=[_tc("finish_gathering", {"summary": "ready", "artifact_type": "document"})]),
    )
    state = _state(session)
    await engine.run_gathering_loop(state)
    assert state.final_artifact_type == "html-app"


async def test_finish_gathering_keeps_a_valid_type_that_differs_from_the_registered_one():
    session = _session_with_plan_sequence(
        _response(tool_calls=[_tc("finish_gathering", {"summary": "ready", "artifact_type": "fullstack-stateless-app"})]),
    )
    state = _state(session)
    await engine.run_gathering_loop(state)
    assert state.final_artifact_type == "fullstack-stateless-app"


async def test_scratchpad_call_is_dispatched_to_the_real_handler(monkeypatch):
    async def fake_handle_scratchpad(session, inp, *, origin):
        assert inp == {"action": "view", "name": "s"}
        assert origin == "page_builder", "the gathering loop runs the page builder's steps"
        return "cell 1: ..."

    monkeypatch.setattr(
        "anton.core.tools.tool_handlers.handle_scratchpad", fake_handle_scratchpad
    )
    session = _session_with_plan_sequence(
        _response(tool_calls=[_tc("scratchpad", {"action": "view", "name": "s"})]),
        _response(tool_calls=[_tc("finish_gathering", {"summary": "ok", "artifact_type": "html-app"})]),
    )
    state = _state(session)
    await engine.run_gathering_loop(state)
    assert state.final_artifact_type == "html-app"
    # The scratchpad result must have reached the model as a tool_result.
    result_blocks = state.messages[2]["content"]
    assert any(b.get("content") == "cell 1: ..." for b in result_blocks)


async def test_ask_user_is_dispatched_via_elicit_not_handle_ask_user(monkeypatch):
    from anton.core.interaction.elicit import AskAnswer

    async def fake_elicit(session, question_id, request):
        return AskAnswer(status="answered", values=("dark",))

    monkeypatch.setattr("anton.core.interaction.elicit.elicit", fake_elicit)
    session = _session_with_plan_sequence(
        _response(tool_calls=[_tc("ask_user", {"question": "Theme?", "options": [{"value": "dark"}, {"value": "light"}]})]),
        _response(tool_calls=[_tc("finish_gathering", {"summary": "ok", "artifact_type": "html-app"})]),
    )
    state = _state(session)
    await engine.run_gathering_loop(state)
    assert state.final_artifact_type == "html-app"
    assert "Theme?" in state.qa_log_markdown()
    assert "dark" in state.qa_log_markdown()


async def test_ask_user_stays_in_the_array_and_is_refused_by_the_gate():
    """It used to be dropped from the schema list when the budget hit zero.

    That is no longer available: the array is the cached prefix for every
    call in phases A-D, and editing it mid-run costs a full cache miss on the
    largest context in the pipeline. The guarantee moves into the gate — the
    tool is offered but the call is refused without reaching `elicit`, and
    the refusal says why.
    """
    from anton.core.interaction.elicit import MAX_QUESTIONS_PER_TURN

    session = _session_with_plan_sequence(
        _response(tool_calls=[_tc("ask_user", {"question": "which theme?", "options": []})]),
        _response(tool_calls=[_tc("finish_gathering", {"summary": "ok", "artifact_type": "html-app"})]),
    )
    session.question_count = MAX_QUESTIONS_PER_TURN  # budget exhausted before gathering starts
    state = _state(session)
    await engine.run_gathering_loop(state)

    tools_seen = session._llm.plan.call_args.kwargs["tools"]
    assert "ask_user" in {t["name"] for t in tools_seen}

    refusals = [
        block["content"]
        for message in state.messages
        if isinstance(message.get("content"), list)
        for block in message["content"]
        if block.get("type") == "tool_result"
    ]
    assert any("budget" in r.lower() for r in refusals)


async def test_round_budget_exhausted_without_finish_gathering(monkeypatch):
    responses = [
        _response(tool_calls=[_tc("scratchpad", {"action": "view", "name": "s"}, id=f"tc{i}")])
        for i in range(engine.MAX_ROUNDS)
    ]
    monkeypatch.setattr(
        "anton.core.tools.tool_handlers.handle_scratchpad",
        AsyncMock(return_value="(empty)"),
    )
    session = _session_with_plan_sequence(*responses)
    state = _state(session)
    await engine.run_gathering_loop(state)
    assert state.final_artifact_type == ""


async def test_re_entry_appends_a_continue_message_instead_of_resetting_history():
    """A second call (from orchestrator's back_to_gathering branch) must
    keep phase 2's brief/confirm exchange in `messages`, not wipe it."""
    session = _session_with_plan_sequence(
        _response(tool_calls=[_tc("finish_gathering", {"summary": "ok", "artifact_type": "html-app"})]),
    )
    state = _state(session)
    state.messages = [{"role": "user", "content": "## User request\n..."}, {"role": "assistant", "content": "brief text"}]
    await engine.run_gathering_loop(state)
    assert state.messages[0]["content"] == "## User request\n..."
    assert state.messages[1]["content"] == "brief text"
    assert "Continue gathering" in state.messages[2]["content"]


async def test_each_round_restarts_the_spinner_before_the_llm_call():
    """`elicit()` stops the host spinner
    for `ask_user` and never restarts it, so a round that follows one must
    signal `reasoning_start` itself — otherwise the gap between the user's
    answer and the model's next reply renders as a silent pause."""
    from anton.core.llm.provider import StreamTaskProgress

    session = _session_with_plan_sequence(
        _response(tool_calls=[_tc("finish_gathering", {"summary": "ok", "artifact_type": "html-app"})]),
    )
    state = _state(session)
    await engine.run_gathering_loop(state)
    assert session.emit.await_count >= 1
    phases = {call.args[0].phase for call in session.emit.await_args_list}
    assert phases == {"reasoning_start"}
    assert all(
        isinstance(call.args[0], StreamTaskProgress) for call in session.emit.await_args_list
    )


async def test_finish_gathering_logs_an_llm_call_and_a_done_node():
    trace = MagicMock()
    session = _session_with_plan_sequence(
        _response(tool_calls=[_tc("finish_gathering", {"summary": "ok", "artifact_type": "html-app"})]),
    )
    state = _state(session, trace_log=trace)
    await engine.run_gathering_loop(state)
    assert trace.llm_call.call_args.kwargs["node"] == "gathering"
    trace.node.assert_called_once_with("gathering", "done", detail="finish_gathering: type=html-app")


async def test_round_budget_exhausted_logs_a_fail_node(monkeypatch):
    responses = [
        _response(tool_calls=[_tc("scratchpad", {"action": "view", "name": "s"}, id=f"tc{i}")])
        for i in range(engine.MAX_ROUNDS)
    ]
    monkeypatch.setattr(
        "anton.core.tools.tool_handlers.handle_scratchpad",
        AsyncMock(return_value="(empty)"),
    )
    trace = MagicMock()
    session = _session_with_plan_sequence(*responses)
    state = _state(session, trace_log=trace)
    await engine.run_gathering_loop(state)
    trace.node.assert_any_call("gathering", "fail", detail="MAX_ROUNDS exhausted without finish_gathering")


async def test_ask_user_dispatch_logs_a_node_with_the_answer(monkeypatch):
    from anton.core.interaction.elicit import AskAnswer

    async def fake_elicit(session, question_id, request):
        return AskAnswer(status="answered", values=("dark",))

    monkeypatch.setattr("anton.core.interaction.elicit.elicit", fake_elicit)
    trace = MagicMock()
    session = _session_with_plan_sequence(
        _response(tool_calls=[_tc("ask_user", {"question": "Theme?", "options": [{"value": "dark"}, {"value": "light"}]})]),
        _response(tool_calls=[_tc("finish_gathering", {"summary": "ok", "artifact_type": "html-app"})]),
    )
    state = _state(session, trace_log=trace)
    await engine.run_gathering_loop(state)
    trace.node.assert_any_call("ask_user", "answered", detail="Theme? -> dark")


async def test_scratchpad_dispatch_logs_input_and_output(monkeypatch):
    async def fake_handle_scratchpad(session, inp, *, origin):
        return "cell 1: ..."

    monkeypatch.setattr(
        "anton.core.tools.tool_handlers.handle_scratchpad", fake_handle_scratchpad
    )
    trace = MagicMock()
    session = _session_with_plan_sequence(
        _response(tool_calls=[_tc("scratchpad", {"action": "view", "name": "s"})]),
        _response(tool_calls=[_tc("finish_gathering", {"summary": "ok", "artifact_type": "html-app"})]),
    )
    state = _state(session, trace_log=trace)
    await engine.run_gathering_loop(state)
    trace.scratchpad.assert_called_once_with(
        node="scratchpad", input={"action": "view", "name": "s"}, output="cell 1: ..."
    )


async def test_a_tool_call_with_a_parse_error_is_asked_to_retry_not_dispatched():
    """Mirrors generate_artifact/engine.py's `_run_loop`: a streamed tool call
    that failed to parse as JSON must not reach dispatch with `input={}` —
    that produces a confusing "missing required field" trail instead of
    telling the model to just re-emit the call."""
    bad_tc = ToolCall(id="tc1", name="finish_gathering", input={}, parse_error="unterminated string")
    session = _session_with_plan_sequence(
        _response(tool_calls=[bad_tc]),
        _response(tool_calls=[_tc("finish_gathering", {"summary": "ok", "artifact_type": "html-app"})]),
    )
    state = _state(session)
    await engine.run_gathering_loop(state)
    assert state.final_artifact_type == "html-app"  # recovered on the retry
    first_result_blocks = state.messages[2]["content"]
    assert "malformed tool input" in first_result_blocks[0]["content"]


# ── Which declared sources count as verified ────────────────────────────────

async def test_a_fetched_web_page_verifies_the_source_it_came_from(monkeypatch):
    """A source that IS a web page is verified by having been fetched.

    Requiring a scratchpad cell instead sends every web-sourced request —
    "turn this article into a dashboard" being the common one — through the
    emergency data loop on every single run, to re-download a page the
    gathering phase already read.
    """
    import anton.core.tools.web_tools as web_tools

    monkeypatch.setattr(
        web_tools, "handle_web_fetch_fallback", AsyncMock(return_value="page body")
    )
    session = _session_with_plan_sequence(
        _response(tool_calls=[_tc("web_fetch", {"url": "https://example.com/a"})]),
        _response(tool_calls=[_tc("finish_gathering", {
            "artifact_type": "html-app",
            "notes": "read it",
            "data_sources": ["the article"],
        })]),
    )
    state = _state(session)

    await engine.run_gathering_loop(state)

    assert state.declared_sources == ["the article"]
    assert state.unverified_sources == []


async def test_a_web_tool_outcome_is_unwrapped_to_its_text(monkeypatch):
    """Both web fallbacks return a `ToolOutcome`. Passed through as-is, the
    model's tool_result and the `web_notes` excerpt carried
    `ToolOutcome(content='...', ok=True)` — the dataclass repr instead of the
    page."""
    import anton.core.tools.web_tools as web_tools
    from anton.core.tools.registry import ToolOutcome

    monkeypatch.setattr(
        web_tools, "handle_web_fetch_fallback",
        AsyncMock(return_value=ToolOutcome(content="page body", ok=True)),
    )
    session = _session_with_plan_sequence(
        _response(tool_calls=[_tc("web_fetch", {"url": "https://example.com/a"})]),
        _response(tool_calls=[_tc("finish_gathering", {"artifact_type": "html-app", "summary": "read"})]),
    )
    state = _state(session)

    await engine.run_gathering_loop(state)

    assert state.web_calls[0]["excerpt"] == "page body"
    results = [b for m in state.messages if isinstance(m["content"], list)
               for b in m["content"] if b.get("type") == "tool_result"]
    assert results[0]["content"] == "page body"


async def test_a_source_nothing_was_run_against_stays_unverified():
    """The condition the emergency data loop exists for: the model declared
    a source it never touched."""
    session = _session_with_plan_sequence(
        _response(tool_calls=[_tc("finish_gathering", {
            "artifact_type": "html-app",
            "notes": "assumed",
            "data_sources": ["orders table"],
        })]),
    )
    state = _state(session)

    await engine.run_gathering_loop(state)

    assert state.unverified_sources == ["orders table"]


async def test_only_cells_that_ran_are_recorded_for_the_data_notes(monkeypatch):
    """A live run recorded an exec the single-scratchpad guard had
    refused: both generators then received its code with the
    refusal text as its "Output". A refused or failed cell is not working
    data-access code and stays out of `scratchpad_execs`."""
    from anton.core.tools.registry import ToolOutcome

    outcomes = iter([
        ToolOutcome(content="You already have an active scratchpad ('rentals_app') …",
                    ok=True, reason="new_scratchpad_challenged"),
        ToolOutcome(content="Traceback … UndefinedTable", ok=False, reason="cell_error"),
        ToolOutcome(content="[output] 504 rows", ok=True),
        "plain string result",
    ])

    async def fake_handle_scratchpad(session, inp, *, origin):
        return next(outcomes)

    monkeypatch.setattr(
        "anton.core.tools.tool_handlers.handle_scratchpad", fake_handle_scratchpad
    )
    execs = [
        _tc("scratchpad", {"action": "exec", "name": "hr", "code": "print(1)"}, id="a"),
        _tc("scratchpad", {"action": "exec", "name": "rentals_app", "code": "bad()"}, id="b"),
        _tc("scratchpad", {"action": "exec", "name": "rentals_app", "code": "print(2)"}, id="c"),
        _tc("scratchpad", {"action": "exec", "name": "rentals_app", "code": "print(3)"}, id="d"),
    ]
    session = _session_with_plan_sequence(
        _response(tool_calls=execs),
        _response(tool_calls=[_tc("finish_gathering", {"summary": "ok", "artifact_type": "html-app"})]),
    )
    state = _state(session)
    await engine.run_gathering_loop(state)
    assert [(x["code"], x["output"]) for x in state.scratchpad_execs] == [
        ("print(2)", "[output] 504 rows"),
        ("print(3)", "plain string result"),
    ]
    # The model still sees every result, refusal included — only the notes skip it.
    result_blocks = state.messages[2]["content"]
    assert len(result_blocks) == 4


async def test_a_cell_that_left_out_action_is_recorded_and_verifies_its_source(monkeypatch):
    """A call with `code` and no `action` runs as `exec`: its cell goes into
    the data notes, and the source it ran against counts as verified."""
    from anton.core.tools.registry import ToolOutcome

    async def fake_handle_scratchpad(session, inp, *, origin):
        return ToolOutcome(content="[output] 504 rows", ok=True)

    monkeypatch.setattr(
        "anton.core.tools.tool_handlers.handle_scratchpad", fake_handle_scratchpad
    )
    session = _session_with_plan_sequence(
        _response(tool_calls=[_tc("scratchpad", {"name": "hr", "code": "print(2)"})]),
        _response(tool_calls=[_tc("finish_gathering", {
            "summary": "ok",
            "artifact_type": "html-app",
            "data_sources": ["hr table"],
        })]),
    )
    state = _state(session)
    await engine.run_gathering_loop(state)
    assert [(x["code"], x["output"]) for x in state.scratchpad_execs] == [("print(2)", "[output] 504 rows")]
    assert state.unverified_sources == []


_SITES = "site,lat,lon\nToronto,43.7,-79.4\nAustin,30.3,-97.7"


def _finish(artifact_type="html-app", mark="known_data"):
    return _response(tool_calls=[_tc("finish_gathering", {
        "artifact_type": artifact_type,
        "summary": "the rows are in the known data",
        "data_sources": ["sites"],
        "data_findings": [{"source": "sites", "verified_by": mark}],
    })])


async def test_a_source_whose_rows_are_in_known_data_is_verified():
    state = _state(_session_with_plan_sequence(_finish()), known_data=_SITES)
    await engine.run_gathering_loop(state)
    assert state.unverified_sources == []
    assert state.known_data_verified == ["sites"]


async def test_an_unmarked_source_stays_unverified_despite_known_data():
    state = _state(_session_with_plan_sequence(_finish(mark="")), known_data=_SITES)
    await engine.run_gathering_loop(state)
    assert state.unverified_sources == ["sites"]


@pytest.mark.parametrize("artifact_type, known_data", [
    ("fullstack-stateless-app", _SITES),
    ("html-app", ""),
])
async def test_the_mark_does_not_count_where_known_data_cannot_stand_in_for_code(artifact_type, known_data):
    state = _state(_session_with_plan_sequence(_finish(artifact_type=artifact_type)), known_data=known_data)
    await engine.run_gathering_loop(state)
    assert state.unverified_sources == ["sites"]


async def test_marked_rows_skip_the_data_loop_and_reach_the_page_builder(tmp_path: Path):
    from anton.core.tools.generate_artifact import orchestrator

    state = _state(_session_with_plan_sequence(_finish()), known_data=_SITES, artifact_path=tmp_path)
    await engine.run_gathering_loop(state)
    # The session's fake LLM has no `generate_object`: a decision call fails.
    assert await orchestrator._data_phase(state) is None
    assert [s.outcome for s in state.trace if s.node == "data_check"] == ["skipped"]
    assert _SITES in orchestrator._spec_context(state)


async def test_a_web_call_is_refused_when_the_session_has_internet_research_off(monkeypatch):
    """The tool isn't offered then, but a model can still name it."""
    import anton.core.tools.web_tools as web_tools

    fetch = AsyncMock(return_value="page body")
    monkeypatch.setattr(web_tools, "handle_web_fetch_fallback", fetch)
    session = _session_with_plan_sequence(
        _response(tool_calls=[_tc("web_fetch", {"url": "https://example.com/a"})]),
        _response(tool_calls=[_tc("finish_gathering", {
            "artifact_type": "html-app", "notes": "n", "data_sources": [],
        })]),
    )
    session._internet_research_enabled = False
    state = _state(session)

    await engine.run_gathering_loop(state)

    fetch.assert_not_awaited()
    assert state.web_calls == []
    assert any("internet research is turned off" in str(m.get("content")) for m in state.messages)


# ── The page builder only reads ───────────────────────────────────────────
#
# The write gate refuses, with no card, a builder step that would need one.
# The gathering loop records it as a skipped step and can still finish from
# the data it has.

_CHANGE = "change data in a connected source"


def _read_only_refusal():
    from anton.core.utils.scratchpad import WRITE_REFUSED_READ_ONLY, ReadOnlyRefusal

    return ReadOnlyRefusal(
        content=f"Not run: the page builder only reads data, and this step would {_CHANGE}, which needs the "
                "user's approval. Nothing in this cell ran.",
        ok=True, reason=WRITE_REFUSED_READ_ONLY, change=_CHANGE,
    )


def _builder_exec(id="exec", **extra):
    return _tc("scratchpad", {"action": "exec", "name": "main", "code": "load_sites()",
                              "one_line_description": "Load the sites", **extra}, id=id)


async def test_gathering_finishes_after_a_read_only_refusal(monkeypatch):
    """The refused step blocks a finish in the same response, with words
    that don't ask for a fix, and the next round finishes from the known
    data. The step is recorded as skipped, not as a cell that ran."""
    from anton.core.tools.generate_artifact.state import SkippedStep

    scratchpad = AsyncMock(return_value=_read_only_refusal())
    monkeypatch.setattr("anton.core.tools.tool_handlers.handle_scratchpad", scratchpad)
    same_response = _finish().tool_calls[0]
    session = _session_with_plan_sequence(_response(tool_calls=[_builder_exec(), same_response]), _finish())
    state = _state(session, known_data=_SITES)
    await engine.run_gathering_loop(state)
    rejected = state.messages[2]["content"][1]["content"]
    assert rejected.startswith("Not finished: a step in this response did not run because the page builder only "
                               "reads data, and it won't run if sent again.")
    assert "fix" not in rejected
    assert state.gathering_complete and session._llm.code.call_count == 1
    assert (state.unverified_sources, state.known_data_verified) == ([], ["sites"])
    assert state.scratchpad_execs == []
    assert state.skipped_steps == [SkippedStep(description="Load the sites", change=_CHANGE)]
    assert scratchpad.await_args.kwargs == {"origin": "page_builder"}


async def test_on_the_last_round_a_finish_after_a_refused_step_stands(monkeypatch):
    """No response follows the last round, so a finish beside the refused
    step there completes gathering with its `known_data` marks, rather than
    losing both. Before the last round the same response still waits."""
    from anton.core.tools.generate_artifact.state import SkippedStep

    monkeypatch.setattr("anton.core.tools.tool_handlers.handle_scratchpad",
                        AsyncMock(return_value=_read_only_refusal()))
    monkeypatch.setattr(engine, "MAX_ROUNDS", 2)
    same_response = _finish().tool_calls[0]
    batch = _response(tool_calls=[_builder_exec(), same_response])
    session = _session_with_plan_sequence(batch, batch)
    state = _state(session, known_data=_SITES)
    await engine.run_gathering_loop(state)
    assert state.messages[2]["content"][1]["content"].startswith("Not finished:"), "round 1 of 2 waits"
    assert state.messages[4]["content"][1]["content"] == "ok", "round 2 of 2 finishes"
    assert state.gathering_complete and (state.unverified_sources, state.known_data_verified) == ([], ["sites"])
    assert state.skipped_steps == [SkippedStep(description="Load the sites", change=_CHANGE)] * 2


async def test_a_refused_step_without_the_data_leaves_the_source_for_the_data_loop(monkeypatch):
    monkeypatch.setattr("anton.core.tools.tool_handlers.handle_scratchpad",
                        AsyncMock(return_value=_read_only_refusal()))
    session = _session_with_plan_sequence(_response(tool_calls=[_builder_exec()]), _finish(mark=""))
    state = _state(session)
    await engine.run_gathering_loop(state)
    assert state.gathering_complete and state.unverified_sources == ["sites"]
    assert len(state.skipped_steps) == 1


async def test_a_refused_static_completion_does_not_ask_for_a_successful_exec(tmp_path, monkeypatch):
    """Act first, one-call static completion: the refused exec leaves
    collection open with words that tell the model the step won't run, not
    that it needs a successful exec, and the next round finishes."""
    monkeypatch.setattr("anton.core.tools.tool_handlers.handle_scratchpad",
                        AsyncMock(return_value=_read_only_refusal()))
    completion = {"summary": "sites", "data_sources": ["sites"]}
    session = _session_with_plan_sequence(
        _response(tool_calls=[_builder_exec(complete_static_artifact=completion)]), _finish(),
    )
    state = _state(session, artifact_path=tmp_path, act_first=True, known_data=_SITES)
    await engine.run_gathering_loop(state)
    result = state.messages[2]["content"][0]["content"]
    assert result.startswith(_read_only_refusal().content)
    assert result.endswith("\nCollection remains open: a step in this response did not run because the page "
                           "builder only reads data, and it won't run if sent again. Read its result, then call "
                           "finish_gathering on its own with the data already gathered or available from the "
                           "chat, or name the data you couldn't get.")
    assert "Completion requires a successful exec" not in result
    assert state.gathering_complete and session._llm.code.call_count == 1
    assert state.unverified_sources == []


async def test_a_web_call_is_refused_when_the_session_offers_no_web_tools(monkeypatch):
    """cloud_turn: internet research on, no web tools for the agent."""
    import anton.core.tools.web_tools as web_tools

    fetch = AsyncMock(return_value="page body")
    monkeypatch.setattr(web_tools, "handle_web_fetch_fallback", fetch)
    session = _session_with_plan_sequence(
        _response(tool_calls=[_tc("web_fetch", {"url": "https://example.com/a"})]),
        _response(tool_calls=[_tc("finish_gathering", {
            "artifact_type": "html-app", "notes": "n", "data_sources": [],
        })]),
    )
    session._native_web_tools = set()
    session._fallback_web_tools = set()
    state = _state(session)

    await engine.run_gathering_loop(state)

    fetch.assert_not_awaited()
    assert state.web_calls == []
    assert any("Fetch pages and APIs with code in the scratchpad" in str(m.get("content")) for m in state.messages)


async def test_nudge_finish_recovers_plain_text_exit_after_scratchpad_exec(monkeypatch):
    from anton.core.tools.registry import ToolOutcome
    import anton.core.tools.tool_handlers as handlers

    monkeypatch.setattr(handlers, "handle_scratchpad", AsyncMock(return_value=ToolOutcome("saved rows", ok=True)))
    session = _session_with_plan_sequence(
        _response(tool_calls=[_tc("scratchpad", {"action": "exec", "name": "g", "code": "print('ok')"})]),
        _response(content="I saved the data to observed-data.json."),
        _response(tool_calls=[_tc("finish_gathering", {
            "artifact_type": "html-app", "summary": "all metrics verified", "data_sources": ["sales"],
        })]),
    )
    state = _state(session)
    await engine.run_gathering_loop(state)
    assert state.gathering_complete is True
    assert state.final_artifact_type == "html-app"
    assert session._llm.code.call_count == 2
    assert any(
        m["role"] == "user" and "without calling `finish_gathering`" in str(m.get("content"))
        for m in state.messages
    )


async def test_nudge_finish_fires_at_most_once(monkeypatch):
    from anton.core.tools.registry import ToolOutcome
    import anton.core.tools.tool_handlers as handlers

    monkeypatch.setattr(handlers, "handle_scratchpad", AsyncMock(return_value=ToolOutcome("saved rows", ok=True)))
    session = _session_with_plan_sequence(
        _response(tool_calls=[_tc("scratchpad", {"action": "exec", "name": "g", "code": "print('ok')"})]),
        _response(content="First plain text exit."),
        _response(content="Second plain text exit."),
    )
    state = _state(session)
    await engine.run_gathering_loop(state)
    assert state.gathering_complete is False
    assert state.gathering_notes == "Second plain text exit."
    assert session._llm.code.call_count == 2


async def test_nudge_finish_recovers_empty_reply_without_breaking_role_alternation(monkeypatch):
    from anton.core.llm.openai import (
        _translate_messages,
        _translate_messages_to_responses_input,
    )
    from anton.core.tools.registry import ToolOutcome
    import anton.core.tools.tool_handlers as handlers

    monkeypatch.setattr(handlers, "handle_scratchpad", AsyncMock(return_value=ToolOutcome("saved rows", ok=True)))

    # Case 1: empty text after source call -> merges nudge into preceding user/tool_result turn and recovers
    session_recover = _session_with_plan_sequence(
        _response(tool_calls=[_tc("scratchpad", {"action": "exec", "name": "g", "code": "print('ok')"})]),
        _response(content=""),
        _response(tool_calls=[_tc("finish_gathering", {
            "artifact_type": "html-app", "summary": "recovered after empty stop", "data_sources": ["sales"],
        })]),
    )
    state_recover = _state(session_recover)
    await engine.run_gathering_loop(state_recover)
    assert state_recover.gathering_complete is True
    assert state_recover.final_artifact_type == "html-app"
    assert session_recover._llm.code.call_count == 2
    roles = [m["role"] for m in state_recover.messages]
    assert all(a != b for a, b in zip(roles, roles[1:])), f"consecutive roles: {roles}"
    # Verify OpenAI Chat Completions and Responses translators accept the merged message cleanly
    chat_msgs = _translate_messages("sys", state_recover.messages)
    assert any(m.get("role") == "user" and "without calling `finish_gathering`" in str(m.get("content")) for m in chat_msgs)
    resp_items = _translate_messages_to_responses_input(state_recover.messages)
    assert any(it.get("role") == "user" and "without calling `finish_gathering`" in str(it.get("content")) for it in resp_items)

    # Case 2: empty text twice -> nudges at most once, still preserves strict role alternation
    session_twice = _session_with_plan_sequence(
        _response(tool_calls=[_tc("scratchpad", {"action": "exec", "name": "g", "code": "print('ok')"})]),
        _response(content=""),
        _response(content=""),
    )
    state_twice = _state(session_twice)
    await engine.run_gathering_loop(state_twice)
    assert state_twice.gathering_complete is False
    assert state_twice.gathering_notes == ""
    assert session_twice._llm.code.call_count == 2
    roles_twice = [m["role"] for m in state_twice.messages]
    assert all(a != b for a, b in zip(roles_twice, roles_twice[1:])), f"consecutive roles: {roles_twice}"


async def test_nudge_finish_skips_when_no_source_calls(monkeypatch):
    # No source calls -> no nudge even with non-empty plain text or empty text
    session_no_src = _session_with_plan_sequence(_response(content="Nothing to fetch."))
    state_no_src = _state(session_no_src)
    await engine.run_gathering_loop(state_no_src)
    assert session_no_src._llm.plan.call_count == 1
    assert session_no_src._llm.code.call_count == 0

    session_empty_no_src = _session_with_plan_sequence(_response(content=""))
    state_empty_no_src = _state(session_empty_no_src)
    await engine.run_gathering_loop(state_empty_no_src)
    assert session_empty_no_src._llm.plan.call_count == 1
    assert session_empty_no_src._llm.code.call_count == 0


async def test_nudge_finish_skips_on_last_round_and_unanswered_question(monkeypatch):
    from anton.core.tools.registry import ToolOutcome
    import anton.core.tools.tool_handlers as handlers

    monkeypatch.setattr(handlers, "handle_scratchpad", AsyncMock(return_value=ToolOutcome("ok", ok=True)))
    # Last round boundary: MAX_ROUNDS=2 -> round 1 is last round, must not nudge
    monkeypatch.setattr(engine, "MAX_ROUNDS", 2)
    session_last = _session_with_plan_sequence(
        _response(tool_calls=[_tc("scratchpad", {"action": "exec", "name": "g", "code": "print('ok')"})]),
        _response(content="Done on last round."),
    )
    state_last = _state(session_last)
    await engine.run_gathering_loop(state_last)
    assert session_last._llm.code.call_count == 1
    assert state_last.gathering_notes == "Done on last round."

    # Unanswered question guard
    monkeypatch.setattr(engine, "MAX_ROUNDS", 5)
    session_unanswered = _session_with_plan_sequence(
        _response(tool_calls=[_tc("scratchpad", {"action": "exec", "name": "g", "code": "print('ok')"})]),
        _response(content="Waiting on user."),
    )
    state_unanswered = _state(session_unanswered)
    state_unanswered.question_unanswered = True
    await engine.run_gathering_loop(state_unanswered)
    assert session_unanswered._llm.code.call_count == 1
    assert state_unanswered.gathering_notes == "Waiting on user."

    # Winding-down guard: must not append dangling nudge when budget is already spent
    session_winding = _session_with_plan_sequence(
        _response(tool_calls=[_tc("scratchpad", {"action": "exec", "name": "g", "code": "print('ok')"})]),
        _response(content="Partial notes before budget hit."),
    )
    state_winding = _state(session_winding)
    checks = iter([False, False, True])
    state_winding.winding_down = lambda: next(checks, True)
    await engine.run_gathering_loop(state_winding)
    assert session_winding._llm.code.call_count == 1
    assert state_winding.gathering_notes == "Partial notes before budget hit."
    assert state_winding.messages[-1] == {"role": "assistant", "content": "Partial notes before budget hit."}
