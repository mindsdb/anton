from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from anton.core.llm.provider import (
    LLMResponse,
    StreamComplete,
    ToolCall,
    TransientProviderError,
    Usage,
)
from anton.core.llm.client import LLMClient
from anton.core.tools.generate_artifact.engine import _run_loop
from anton.core.tools.generate_artifact.state import GEN_WRITE_MAX_TOKENS
from anton.core.tools.generate_artifact.sub_tools import (
    FILE_BEGIN_MARKER,
    FILE_END_MARKER,
)


def _body(text: str, *, closed: bool = True) -> str:
    """A file body the way the model sends it: plain text between the markers.

    `closed=False` reproduces a reply cut off before the end marker — the only
    signal that a body is incomplete, and the reason the protocol can tell a
    truncated file from a finished one at all.
    """
    tail = f"\n{FILE_END_MARKER}" if closed else ""
    return f"{FILE_BEGIN_MARKER}\n{text}{tail}"


def _resp(tool_calls, body: str | None = None):
    return LLMResponse(content=body or "", tool_calls=tool_calls,
                       usage=Usage(input_tokens=1, output_tokens=1), stop_reason="tool_use")


async def _one_event_stream(response):
    yield StreamComplete(response=response)


def _stream_mock(*responses):
    """`plan_stream`/`code_stream` fake: each call returns a fresh one-event
    stream. A single response repeats on every call (mirrors
    `AsyncMock(return_value=...)`); several are consumed one per call
    (mirrors `AsyncMock(side_effect=[...])`)."""
    if len(responses) == 1:
        response = responses[0]
        return Mock(side_effect=lambda **kw: _one_event_stream(response))
    return Mock(side_effect=[_one_event_stream(r) for r in responses])


async def test_run_loop_allows_no_files_when_not_required(tmp_path: Path):
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    # Round 0 (plan): call finish immediately, writing nothing.
    session._llm.plan_stream = _stream_mock(
        _resp([ToolCall(id="1", name="finish", input={"summary": "pad `a` cell 2: 100 rows"})])
    )
    result = await _run_loop(
        session=session,
        system="s",
        kickoff="k",
        artifact_path=tmp_path,
        require_files=False,
        node_label="fetch_data_sample", skipped_steps=[],
    )
    assert isinstance(result, dict)
    assert result["files_written"] == []
    assert result["summary"] == "pad `a` cell 2: 100 rows"


async def test_run_loop_still_requires_files_by_default(tmp_path: Path):
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._llm.plan_stream = _stream_mock(
        _resp([ToolCall(id="1", name="finish", input={"summary": "done"})])
    )
    result = await _run_loop(
        session=session, system="s", kickoff="k", artifact_path=tmp_path,
        node_label="generate_frontend", skipped_steps=[],
    )
    assert isinstance(result, str)
    assert "without writing any files" in result


async def test_run_loop_records_scratchpad_execs(tmp_path: Path, monkeypatch):
    import anton.core.tools.tool_handlers as tool_handlers

    monkeypatch.setattr(
        tool_handlers, "handle_scratchpad", AsyncMock(return_value="cell 1 ok: 100 rows")
    )
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._llm.plan_stream = _stream_mock(
        _resp([
            ToolCall(
                id="1", name="scratchpad",
                input={"action": "exec", "name": "pad", "code": "print(df.head())"},
            ),
            # Non-exec actions must not be recorded.
            ToolCall(id="2", name="scratchpad", input={"action": "view", "name": "pad"}),
            ToolCall(id="3", name="finish", input={"summary": "done"}),
        ])
    )
    result = await _run_loop(
        session=session, system="s", kickoff="k",
        artifact_path=tmp_path, require_files=False,
        node_label="fetch_data_sample", skipped_steps=[],
    )
    assert isinstance(result, dict)
    assert result["scratchpad_execs"] == [
        {"name": "pad", "code": "print(df.head())", "output": "cell 1 ok: 100 rows", "ok": True}
    ]


async def test_run_loop_records_no_cell_that_never_ran(tmp_path: Path, monkeypatch):
    """A cell the write gate refused is no data-access code that ran."""
    import anton.core.tools.tool_handlers as tool_handlers
    from anton.core.tools.registry import ToolOutcome

    refused = ToolOutcome(content="Not run: this step would change data", ok=True, reason="write_not_approved")
    monkeypatch.setattr(
        tool_handlers, "handle_scratchpad", AsyncMock(side_effect=[refused, "cell 2 ok: 100 rows"])
    )
    session = AsyncMock()
    session._llm.plan_stream = _stream_mock(
        _resp([
            ToolCall(
                id="1", name="scratchpad",
                input={"action": "exec", "name": "pad", "code": "cur.execute('DELETE FROM orders')"},
            ),
            ToolCall(
                id="2", name="scratchpad",
                input={"action": "exec", "name": "pad", "code": "print(df.head())"},
            ),
            ToolCall(id="3", name="finish", input={"summary": "done"}),
        ])
    )
    skipped: list = []
    result = await _run_loop(
        session=session, system="s", kickoff="k",
        artifact_path=tmp_path, require_files=False,
        node_label="fetch_data_sample", skipped_steps=skipped,
    )
    assert isinstance(result, dict)
    assert result["scratchpad_execs"] == [
        {"name": "pad", "code": "print(df.head())", "output": "cell 2 ok: 100 rows", "ok": True}
    ]
    assert skipped == [], "a chat card's refusal is no read-only refusal"


def _read_only_refusal(change: str):
    from anton.core.utils.scratchpad import WRITE_REFUSED_READ_ONLY, ReadOnlyRefusal

    return ReadOnlyRefusal(content=f"Not run: the page builder only reads data, and this step would {change}",
                           ok=True, reason=WRITE_REFUSED_READ_ONLY, change=change)


async def test_run_loop_records_the_steps_it_skipped_read_only(tmp_path: Path, monkeypatch):
    """The page builder only reads: a step the gate refused that way goes
    into the caller's list with its description and what it would change,
    so the result can name it, and it is no data-access code that ran. A
    refused reset skips no data."""
    import anton.core.tools.tool_handlers as tool_handlers
    from anton.core.tools.generate_artifact.state import SkippedStep
    from anton.core.tools.registry import ToolOutcome
    from anton.core.utils.scratchpad import WRITE_REFUSED_READ_ONLY

    reset = ToolOutcome(content="Not run: the page builder only reads data", ok=True, reason=WRITE_REFUSED_READ_ONLY)
    monkeypatch.setattr(tool_handlers, "handle_scratchpad", AsyncMock(side_effect=[
        _read_only_refusal("change data in a connected source"), reset,
        _read_only_refusal("overwrite `report.pdf`"), "cell ok",
    ]))
    session = AsyncMock()
    session._llm.plan_stream = _stream_mock(_resp([
        ToolCall(id="1", name="scratchpad", input={"action": "exec", "name": "pad", "code": "update()",
                                                   "one_line_description": "Update the suppliers"}),
        ToolCall(id="2", name="scratchpad", input={"action": "reset", "name": "pad"}),
        ToolCall(id="3", name="scratchpad", input={"action": "exec", "name": "pad", "code": "save()"}),
        ToolCall(id="4", name="scratchpad", input={"action": "exec", "name": "pad", "code": "read()"}),
        ToolCall(id="9", name="finish", input={"summary": "done"}),
    ]))
    earlier = SkippedStep(description="Load the sites", change="run code the check couldn't read")
    skipped = [earlier]
    result = await _run_loop(session=session, system="s", kickoff="k", artifact_path=tmp_path,
                             require_files=False, node_label="fetch_data_sample", skipped_steps=skipped)
    assert skipped == [
        earlier,
        SkippedStep(description="Update the suppliers", change="change data in a connected source"),
        SkippedStep(description="", change="overwrite `report.pdf`"),
    ], "appended after the steps the caller's list already held"
    assert "skipped_steps" not in result
    assert [e["code"] for e in result["scratchpad_execs"]] == ["read()"]
    assert [c.kwargs for c in tool_handlers.handle_scratchpad.await_args_list] == [{"origin": "page_builder"}] * 4


async def test_every_run_loop_ending_keeps_the_skipped_steps(tmp_path: Path, monkeypatch):
    """A loop that ends without `finish`, runs out of rounds or out of
    budget, or fails with an error string, has still put each step it
    skipped read-only in the caller's list."""
    from types import SimpleNamespace

    import anton.core.tools.generate_artifact.engine as engine_mod
    import anton.core.tools.tool_handlers as tool_handlers
    from anton.core.tools.generate_artifact.spend import WIND_DOWN_ROUNDS

    monkeypatch.setattr(tool_handlers, "handle_scratchpad",
                        AsyncMock(return_value=_read_only_refusal("change data in a connected source")))
    exec_call = _resp([ToolCall(id="1", name="scratchpad", input={"action": "exec", "name": "pad", "code": "x"})])
    prose = LLMResponse(content="that is all", tool_calls=[], usage=Usage(input_tokens=1, output_tokens=1),
                        stop_reason="end_turn")
    finish = _resp([ToolCall(id="2", name="finish", input={"summary": "couldn't get the sites"})])
    session = AsyncMock()
    session._llm.plan_stream = _stream_mock(exec_call)

    async def ending(*, require_files: bool, **kw) -> tuple[object, int]:
        skipped: list = []
        result = await _run_loop(session=session, system="s", kickoff="k", artifact_path=tmp_path,
                                 require_files=require_files, node_label="generate_frontend",
                                 skipped_steps=skipped, **kw)
        return result, len(skipped)

    for require_files, expected in ((False, dict), (True, str)):
        session._llm.code_stream = _stream_mock(prose)
        stopped, count = await ending(require_files=require_files)
        assert (type(stopped), count) == (expected, 1)
    assert stopped.startswith("generator stopped without writing files")

    session._llm.code_stream = _stream_mock(finish)
    finished, count = await ending(require_files=True)
    assert (finished, count) == ("generator finished without writing any files.", 1)

    monkeypatch.setattr(engine_mod, "MAX_ROUNDS", 2)
    session._llm.code_stream = _stream_mock(exec_call)
    for require_files, expected in ((False, dict), (True, str)):
        exhausted, count = await ending(require_files=require_files)
        assert (type(exhausted), count) == (expected, 2)
    assert exhausted.startswith("generator exceeded round budget")

    # Each wind-down round runs its cell; the one after them stops the loop.
    monkeypatch.setattr(engine_mod, "MAX_ROUNDS", WIND_DOWN_ROUNDS + 2)
    over, count = await ending(require_files=False, spend=SimpleNamespace(should_wind_down=lambda: True))
    assert (over.get("over_budget"), count) == (True, WIND_DOWN_ROUNDS)


async def test_run_loop_records_a_cell_that_left_out_action(tmp_path: Path, monkeypatch):
    """A call with `code` and no `action` runs as `exec`, so it is data-access code that ran."""
    import anton.core.tools.tool_handlers as tool_handlers

    monkeypatch.setattr(
        tool_handlers, "handle_scratchpad", AsyncMock(return_value="cell 1 ok: 100 rows")
    )
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._llm.plan_stream = _stream_mock(
        _resp([
            ToolCall(id="1", name="scratchpad", input={"name": "pad", "code": "print(df.head())"}),
            ToolCall(id="2", name="finish", input={"summary": "done"}),
        ])
    )
    result = await _run_loop(
        session=session, system="s", kickoff="k",
        artifact_path=tmp_path, require_files=False,
        node_label="fetch_data_sample", skipped_steps=[],
    )
    assert isinstance(result, dict)
    assert result["scratchpad_execs"] == [
        {"name": "pad", "code": "print(df.head())", "output": "cell 1 ok: 100 rows", "ok": True}
    ]


def _resp_capped(tool_calls, *, output_tokens: int, body: str | None = None):
    """A reply whose output hit the cap — the truncation signal."""
    return LLMResponse(content=body or "", tool_calls=tool_calls,
                       usage=Usage(input_tokens=1, output_tokens=output_tokens),
                       stop_reason="stop")


async def test_run_loop_rejects_write_file_without_content(tmp_path: Path):
    """Cut off before `content`: the key is absent. This used to write a 0-byte file and report success."""
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._llm.plan_stream = _stream_mock(
        _resp([ToolCall(id="1", name="write_file", input={"path": "index.html"})])
    )
    session._llm.code_stream = _stream_mock(
        _resp([ToolCall(id="2", name="finish", input={"summary": "gave up"})])
    )
    result = await _run_loop(
        session=session, system="s", kickoff="k", artifact_path=tmp_path,
        require_files=False, node_label="generate_frontend", skipped_steps=[],
    )
    assert isinstance(result, dict)
    assert result["files_written"] == []
    assert not (tmp_path / "index.html").exists()


async def test_run_loop_rejects_write_file_with_empty_content(tmp_path: Path):
    """Cut off right after the opening quote: content == ""."""
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._llm.plan_stream = _stream_mock(
        _resp([ToolCall(id="1", name="write_file",
                        input={"path": "index.html", "content": ""})])
    )
    session._llm.code_stream = _stream_mock(
        _resp([ToolCall(id="2", name="finish", input={"summary": "gave up"})])
    )
    result = await _run_loop(
        session=session, system="s", kickoff="k", artifact_path=tmp_path,
        require_files=False, node_label="generate_frontend", skipped_steps=[],
    )
    assert not (tmp_path / "index.html").exists()


async def test_a_truncated_body_writes_nothing(tmp_path: Path):
    """Replaces the old "reject only the LAST tool call of a truncated reply".

    That rule existed because truncation cut a tool argument and the earlier
    calls of the same reply had still landed. With the body in the text there is
    one body per reply, so there is no "earlier call" to preserve: a reply cut
    off before the end marker carries a half-file and must write nothing at all.
    Writing it would put a truncated file on disk with nothing saying so, which
    is the failure this protocol exists to prevent.
    """
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._llm.max_tokens = 100
    session._llm.plan_stream = _stream_mock(
        _resp_capped(
            [ToolCall(id="1", name="write_file", input={"path": "d.html"})],
            output_tokens=100,
            body=_body("<head></head><body><div", closed=False),
        )
    )
    session._llm.code_stream = _stream_mock(
        _resp([ToolCall(id="2", name="finish", input={"summary": "stopped"})])
    )
    result = await _run_loop(
        session=session, system="s", kickoff="k", artifact_path=tmp_path,
        require_files=False, node_label="generate_frontend", skipped_steps=[],
    )
    assert isinstance(result, dict)
    assert result["files_written"] == []
    assert not (tmp_path / "d.html").exists()


async def test_a_body_without_write_file_still_answers_the_reply_s_other_tool_calls(tmp_path: Path):
    """The reply "final chunk + finish, write_file forgotten" put an
    assistant turn with a `finish` tool_use into the history and answered it
    with a bare user text. The next request was
    rejected by the provider (tool_use without tool_result) and the whole
    run ended as "generator crashed". Every tool_use of that reply gets a
    tool_result — `finish` a refusal, not an acceptance — and the advice
    rides as a text block in the same message."""
    from anton.core.tools.generate_artifact.engine import (
        _BODY_WITHOUT_CALL_MSG, _FINISH_REFUSED_BODY_UNWRITTEN_MSG,
    )

    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._llm.max_tokens = None
    session._llm.plan_stream = _stream_mock(
        _resp([ToolCall(id="f1", name="finish", input={"summary": "done"})], body=_body("<h1>Hi</h1>"))
    )
    session._llm.code_stream = _stream_mock(
        _resp([ToolCall(id="w1", name="write_file", input={"path": "index.html", "mode": "w"})]),
        _resp([ToolCall(id="f2", name="finish", input={"summary": "done"})]),
    )
    result = await _run_loop(
        session=session, system="s", kickoff="k", artifact_path=tmp_path,
        node_label="generate_frontend", skipped_steps=[],
    )
    assert isinstance(result, dict) and result["files_written"] == ["index.html"]
    assert (tmp_path / "index.html").read_text() == "<h1>Hi</h1>"

    # The message that answered round 0. The loop passes ONE list object to
    # every call and keeps appending to it, so the recorded argument holds the
    # whole history by now; find the answer by the tool_use id it closes.
    history = session._llm.code_stream.call_args_list[0].kwargs["messages"]
    [reply] = [
        m for m in history
        if m["role"] == "user" and isinstance(m["content"], list)
        and any(b.get("type") == "tool_result" and b.get("tool_use_id") == "f1" for b in m["content"])
    ]
    [answer] = [b for b in reply["content"] if b.get("type") == "tool_result"]
    assert answer["content"] == _FINISH_REFUSED_BODY_UNWRITTEN_MSG
    assert reply["content"][-1] == {"type": "text", "text": _BODY_WITHOUT_CALL_MSG}


async def test_a_cut_off_body_and_a_forgotten_marker_get_different_advice(tmp_path: Path):
    """Same symptom, opposite fixes: re-send it smaller vs. add one line.

    Telling a model that merely forgot the marker that its reply was "cut off"
    makes it regenerate the whole file to recover a single missing line.
    """
    from anton.core.tools.generate_artifact.sub_tools import extract_file_body

    _, cut_off, _ = extract_file_body(_body("x", closed=False), looks_truncated=True)
    _, forgot, _ = extract_file_body(_body("x", closed=False), looks_truncated=False)

    # Cut off: the fix is less content, so the advice is to split — and it must
    # say the shorter part goes in the NEXT REPLY, body included. A live run
    # answered the earlier wording, "emit the first part now, then
    # append the rest on the next turn", by announcing the part and calling
    # write_file with no body at all: it read the sentence as a two-turn plan.
    assert "was cut off" in cut_off
    assert "SHORTER" in cut_off
    assert "NEXT REPLY" in cut_off
    assert "announce" in cut_off

    # Forgot the line: the fix is one line, and the message says so plainly —
    # including that the reply was NOT cut off, so the model does not start
    # regenerating a file that is already complete.
    assert "not cut off" in forgot
    assert "smaller" not in forgot
    assert FILE_END_MARKER in forgot

    # Both must state the outcome: what the model does next depends on whether
    # the file moved, and leaving that to inference is how `mode="a"` doubles.
    assert "nothing was written" in cut_off.lower()
    assert "nothing was written" in forgot.lower()


async def test_run_loop_writes_when_response_is_not_capped(tmp_path: Path):
    """The same call goes through when the output is not capped — the detection must not be blanket."""
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._llm.max_tokens = 100
    session._llm.plan_stream = _stream_mock(
        _resp_capped(
            [ToolCall(id="1", name="write_file", input={"path": "index.html"})],
            output_tokens=42,
            body=_body("<html></html>"),
        )
    )
    session._llm.code_stream = _stream_mock(
        _resp([ToolCall(id="2", name="finish", input={"summary": "ok"})])
    )
    result = await _run_loop(
        session=session, system="s", kickoff="k", artifact_path=tmp_path,
        node_label="generate_frontend", skipped_steps=[],
    )
    assert isinstance(result, dict)
    assert result["files_written"] == ["index.html"]
    assert (tmp_path / "index.html").read_text(encoding="utf-8") == "<html></html>"


async def test_run_loop_ignores_unknown_token_cap(tmp_path: Path):
    """session is an AsyncMock: max_tokens is not an int, output_tokens unknown → no flag.

    This protects every other test in the repo: they drive _run_loop with an
    AsyncMock session and must not suddenly start getting write rejections.
    """
    session = AsyncMock()  # max_tokens will be a mock, not a number
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._llm.plan_stream = _stream_mock(
        _resp([ToolCall(id="1", name="write_file", input={"path": "index.html"})],
              body=_body("<html></html>"))
    )
    session._llm.code_stream = _stream_mock(
        _resp([ToolCall(id="2", name="finish", input={"summary": "ok"})])
    )
    result = await _run_loop(
        session=session, system="s", kickoff="k", artifact_path=tmp_path,
        node_label="generate_frontend", skipped_steps=[],
    )
    assert isinstance(result, dict)
    assert result["files_written"] == ["index.html"]


async def test_append_mode_builds_a_file_across_rounds(tmp_path: Path):
    """Chunked assembly, one part per round.

    Both parts used to ride in a single reply ("several small calls in one reply
    cost one round together"). A reply now carries one body, so each part is its
    own round — and the measured habit that rule encouraged, splitting a file
    that would have fit, goes away with it.
    """
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._llm.plan_stream = _stream_mock(
        _resp([ToolCall(id="1", name="write_file", input={"path": "d.html", "mode": "w"})],
              body=_body("<head>"))
    )
    session._llm.code_stream = _stream_mock(
        _resp([ToolCall(id="2", name="write_file", input={"path": "d.html", "mode": "a"})],
              body=_body("<body></body>")),
        _resp([ToolCall(id="3", name="finish", input={"summary": "chunked"})]),
    )
    result = await _run_loop(
        session=session, system="s", kickoff="k", artifact_path=tmp_path,
        node_label="generate_frontend", skipped_steps=[],
    )
    assert isinstance(result, dict)
    assert result["files_written"] == ["d.html"]
    assert (tmp_path / "d.html").read_text(encoding="utf-8") == "<head><body></body>"


async def test_a_second_write_in_one_reply_is_refused(tmp_path: Path):
    """One body per reply, so the second call has nothing to write.

    Refuse both rather than pick one: guessing which call the body belonged to
    is guessing what lands on disk.
    """
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._llm.plan_stream = _stream_mock(
        _resp([
            ToolCall(id="1", name="write_file", input={"path": "a.html"}),
            ToolCall(id="2", name="write_file", input={"path": "b.html"}),
        ], body=_body("<html></html>"))
    )
    session._llm.code_stream = _stream_mock(
        _resp([ToolCall(id="3", name="finish", input={"summary": "gave up"})])
    )
    result = await _run_loop(
        session=session, system="s", kickoff="k", artifact_path=tmp_path,
        require_files=False, node_label="generate_frontend", skipped_steps=[],
    )
    assert isinstance(result, dict)
    assert result["files_written"] == []
    assert not (tmp_path / "a.html").exists()
    assert not (tmp_path / "b.html").exists()


def test_round_budget_leaves_headroom_for_chunked_writes():
    """Chunked assembly costs rounds: head + sections + scripts + closing tags.

    16 was only enough for a monolithic write. Raised to 20 — but only after
    undelivered content is rejected (task 1), or the loop just gets longer.
    """
    from anton.core.tools.generate_artifact.engine import MAX_ROUNDS

    assert MAX_ROUNDS == 20


async def test_truncation_is_caught_by_stop_reason_when_no_cap_is_readable(tmp_path: Path):
    """`stop_reason: "length"` with no readable cap still has to be recognised.

    The body is unclosed either way, so nothing is written regardless; what
    `stop_reason` decides is WHICH advice the model gets back — see
    `test_a_cut_off_body_and_a_forgotten_marker_get_different_advice`.
    """
    session = AsyncMock()  # max_tokens is a mock → cap is unknown
    session._llm.plan_stream = _stream_mock(
        LLMResponse(
            content=_body("<head></head><body><div", closed=False),
            tool_calls=[ToolCall(id="1", name="write_file", input={"path": "d.html"})],
            usage=Usage(input_tokens=1, output_tokens=50), stop_reason="length",
        )
    )
    session._llm.code_stream = _stream_mock(
        _resp([ToolCall(id="2", name="finish", input={"summary": "stopped"})])
    )
    result = await _run_loop(
        session=session, system="s", kickoff="k", artifact_path=tmp_path,
        require_files=False, node_label="generate_frontend", skipped_steps=[],
    )
    assert isinstance(result, dict)
    assert not (tmp_path / "d.html").exists()


async def test_round_budget_with_files_hands_them_to_the_caller(tmp_path: Path):
    """Budget exhaustion is not evidence the files are bad.

    A complete page was deleted and regenerated because the loop died counting
    its own slides. With files on disk the loop must return a dict so the
    verifier judges the actual output; `finished: False` records how it ended.
    """
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    write_resp = _resp([ToolCall(id="1", name="write_file",
                                 input={"path": "d.html", "mode": "a"})],
                       body=_body("x"))
    session._llm.plan_stream = _stream_mock(write_resp)
    session._llm.code_stream = Mock(side_effect=lambda **kw: _one_event_stream(write_resp))

    result = await _run_loop(
        session=session, system="s", kickoff="k", artifact_path=tmp_path,
        node_label="generate_frontend", skipped_steps=[],
    )
    assert isinstance(result, dict)
    assert result["finished"] is False
    assert result["files_written"] == ["d.html"]
    assert (tmp_path / "d.html").exists()


async def test_round_budget_without_files_is_still_an_error(tmp_path: Path):
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    view_resp = _resp([ToolCall(id="1", name="scratchpad",
                                input={"action": "view", "name": "pad"})])
    session._llm.plan_stream = _stream_mock(view_resp)
    session._llm.code_stream = Mock(side_effect=lambda **kw: _one_event_stream(view_resp))
    import anton.core.tools.tool_handlers as tool_handlers
    from unittest.mock import patch

    with patch.object(tool_handlers, "handle_scratchpad", AsyncMock(return_value="ok")):
        result = await _run_loop(
            session=session, system="s", kickoff="k", artifact_path=tmp_path,
            node_label="generate_frontend", skipped_steps=[],
        )
    assert isinstance(result, str)
    assert "round budget" in result


async def test_round_budget_of_a_fetch_without_files_hands_the_cells_to_the_caller(
    tmp_path: Path, monkeypatch
):
    """A fetch writes no files: running out of rounds is not an error, the
    caller still gets the recorded cells and `finished: False`."""
    import anton.core.tools.tool_handlers as tool_handlers

    monkeypatch.setattr(
        tool_handlers, "handle_scratchpad", AsyncMock(return_value="cell ok: 10 rows")
    )
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    exec_resp = _resp([ToolCall(
        id="1", name="scratchpad",
        input={"action": "exec", "name": "pad", "code": "print(1)"},
    )])
    session._llm.plan_stream = _stream_mock(exec_resp)
    session._llm.code_stream = _stream_mock(exec_resp)

    result = await _run_loop(
        session=session, system="s", kickoff="k", artifact_path=tmp_path,
        require_files=False, node_label="fetch_data_sample", skipped_steps=[],
    )
    assert isinstance(result, dict)
    assert result["finished"] is False
    assert result["files_written"] == []
    assert len(result["scratchpad_execs"]) > 0
    assert all(e["code"] == "print(1)" for e in result["scratchpad_execs"])


async def test_finished_flag_is_true_on_a_clean_finish(tmp_path: Path):
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._llm.plan_stream = _stream_mock(
        _resp([
            ToolCall(id="1", name="write_file", input={"path": "d.html"}),
            ToolCall(id="2", name="finish", input={"summary": "ok"}),
        ], body=_body("<html></html>"))
    )
    result = await _run_loop(
        session=session, system="s", kickoff="k", artifact_path=tmp_path,
        node_label="generate_frontend", skipped_steps=[],
    )
    assert isinstance(result, dict)
    assert result["finished"] is True


async def test_rounds_left_note_rides_on_every_tool_result_message(tmp_path: Path):
    """The model cannot see the budget any other way; near the end it must be
    told to wrap up instead of spending the tail on self-checks."""
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    captured: list[list[dict]] = []

    def _capture_stream(**kw):
        captured.append([m for m in kw["messages"]])
        return _one_event_stream(
            _resp([ToolCall(id=str(len(captured)), name="write_file",
                            input={"path": "d.html", "content": "x", "mode": "a"})])
        )

    session._llm.plan_stream = Mock(side_effect=_capture_stream)
    session._llm.code_stream = Mock(side_effect=_capture_stream)

    await _run_loop(
        session=session, system="s", kickoff="k", artifact_path=tmp_path,
        node_label="generate_frontend", skipped_steps=[],
    )
    # The messages of the LAST round contain every earlier round's results.
    final_messages = captured[-1]
    user_results = [m for m in final_messages if m["role"] == "user"][1:]  # skip kickoff
    notes = [
        b["text"]
        for m in user_results
        for b in m["content"]
        if isinstance(b, dict) and b.get("type") == "text"
    ]
    assert notes, "every tool-result message must carry a rounds-left note"
    assert all("round(s) left" in n for n in notes)
    assert any("wrap up" in n for n in notes), "the tail rounds must tell the model to finish"


# ── Output budget per round, and surviving a dropped stream ──────────────────


async def test_every_round_gets_the_raised_budget_including_round_zero(
    tmp_path: Path,
):
    """Round 0 used to be held at the client default, and that is worth
    remembering rather than silently reversing.

    The reason was real while the body rode in a tool argument: round 0 runs on
    the slower planning model, a tool argument is not streamed, and at the
    raised budget such a call stayed silent long enough to be dropped — 4
    failures out of 4, measured 2026-08-28. At 8192 the same write merely
    truncated, which the loop survives.

    The body is streamed text now, so there is no silence to survive, and the
    cap only cost rounds: measured 2026-09-15, round 0 hit exactly 8192 output
    tokens mid-body and bought nothing. If a future change puts bulk content
    back into a tool argument, this lock is the one to revisit first.
    """
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._llm.plan_stream = _stream_mock(
        _resp([ToolCall(id="1", name="write_file", input={"path": "index.html"})],
              body=_body("<html></html>"))
    )
    session._llm.code_stream = _stream_mock(
        _resp([ToolCall(id="2", name="finish", input={"summary": "ok"})])
    )
    await _run_loop(
        session=session, system="s", kickoff="k", artifact_path=tmp_path,
        node_label="generate_frontend", skipped_steps=[],
    )
    assert session._llm.plan_stream.call_args.kwargs["max_tokens"] == GEN_WRITE_MAX_TOKENS
    assert session._llm.code_stream.call_args.kwargs["max_tokens"] == GEN_WRITE_MAX_TOKENS


class _EffortProvider:
    """Only what `LLMClient.stream_budget` reads from a provider."""

    accepts_large_output = True
    trace_role = None

    def __init__(self, effort: str) -> None:
        self.reasoning_effort = effort


async def test_a_top_effort_raises_each_rounds_budget_to_its_roles_write_budget(
    tmp_path: Path,
):
    """Hidden thinking spends from the round's budget: measured on
    `sonnet-5-5`, every round at max spent all of 20480, and all of 65536,
    thinking and wrote nothing; at 128000 it wrote the page. Round 0 runs on
    the planning model and later rounds on the coding model, so each takes
    its own role's write budget: max on planning here, xhigh on coding."""
    client = LLMClient(
        planning_provider=_EffortProvider("max"), planning_model="p",
        coding_provider=_EffortProvider("xhigh"), coding_model="c",
    )
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._llm.stream_budget = client.stream_budget
    session._llm.plan_stream = _stream_mock(
        _resp([ToolCall(id="1", name="write_file", input={"path": "index.html"})],
              body=_body("<html></html>"))
    )
    session._llm.code_stream = _stream_mock(
        _resp([ToolCall(id="2", name="finish", input={"summary": "ok"})])
    )
    await _run_loop(
        session=session, system="s", kickoff="k", artifact_path=tmp_path,
        node_label="generate_frontend", skipped_steps=[],
    )
    assert session._llm.plan_stream.call_args.kwargs["max_tokens"] == 128000
    assert session._llm.code_stream.call_args.kwargs["max_tokens"] == 32768


async def test_truncation_on_a_write_round_is_judged_against_its_own_budget(
    tmp_path: Path,
):
    """A big chunk must not be mistaken for a truncated one.

    The write rounds run on GEN_WRITE_MAX_TOKENS, so a reply well above the
    client's default is normal. Judging it against the default instead would
    reject the last tool call of every large chunk — the exact failure the
    raised budget exists to remove.
    """
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._llm.max_tokens = 8192          # client default, far below the round's
    session._llm.plan_stream = _stream_mock(
        # An inert round-0 call: the mock session has no workspace, so the read
        # is refused (access denied) and touches nothing.
        _resp([ToolCall(id="0", name="read_text_file", input={"path": "absent.html"})])
    )
    session._llm.code_stream = _stream_mock(
        _resp_capped(
            [ToolCall(id="1", name="write_file", input={"path": "index.html"})],
            output_tokens=12_000,           # > default, < GEN_WRITE_MAX_TOKENS
            body=_body("<html></html>"),
        ),
        _resp([ToolCall(id="2", name="finish", input={"summary": "ok"})]),
    )
    result = await _run_loop(
        session=session, system="s", kickoff="k", artifact_path=tmp_path,
        node_label="generate_frontend", skipped_steps=[],
    )
    assert isinstance(result, dict)
    assert result["files_written"] == ["index.html"]
    assert (tmp_path / "index.html").read_text(encoding="utf-8") == "<html></html>"


def _dropping_stream():
    """A stream that dies mid-iteration, raised as the providers type the drop."""

    async def _gen(**kw):
        if False:  # pragma: no cover - makes this an async generator
            yield None
        raise TransientProviderError(
            "Lost the connection to the model provider mid-response.",
            code="connection_error", session_backoff=True,
        )

    return _gen


async def test_dropped_stream_is_retried_once_with_a_halved_budget(tmp_path: Path):
    """A mid-stream drop must not kill the generation.

    Large tool-call arguments are not streamed incrementally, so the connection
    is silent for the whole generation and can be dropped outright. Retrying on
    the same budget would mostly reproduce it, so the retry halves the budget:
    a shorter call is less likely to be dropped, and if it truncates instead the
    loop already recovers from that.
    """
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._llm.plan_stream = _stream_mock(
        # An inert round-0 call: the mock session has no workspace, so the read
        # is refused (access denied) and touches nothing.
        _resp([ToolCall(id="0", name="read_text_file", input={"path": "absent.html"})])
    )
    good = _one_event_stream(
        _resp([ToolCall(id="1", name="write_file", input={"path": "index.html"})],
              body=_body("<html></html>"))
    )
    finish = _one_event_stream(
        _resp([ToolCall(id="2", name="finish", input={"summary": "ok"})])
    )
    session._llm.code_stream = Mock(
        side_effect=[_dropping_stream()(), good, finish]
    )
    result = await _run_loop(
        session=session, system="s", kickoff="k", artifact_path=tmp_path,
        node_label="generate_frontend", skipped_steps=[],
    )
    assert isinstance(result, dict)
    assert result["files_written"] == ["index.html"]
    budgets = [c.kwargs["max_tokens"] for c in session._llm.code_stream.call_args_list]
    assert budgets[0] == GEN_WRITE_MAX_TOKENS
    assert budgets[1] == GEN_WRITE_MAX_TOKENS // 2


async def test_a_second_drop_in_the_same_round_propagates(tmp_path: Path):
    """One retry, not a loop: a persistently dead connection must surface.

    Retrying forever would spend the whole round budget on a link that is not
    coming back, and report the failure as something else entirely.
    """
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._llm.plan_stream = _stream_mock(
        # An inert round-0 call: the mock session has no workspace, so the read
        # is refused (access denied) and touches nothing.
        _resp([ToolCall(id="0", name="read_text_file", input={"path": "absent.html"})])
    )
    session._llm.code_stream = Mock(
        side_effect=[_dropping_stream()(), _dropping_stream()()]
    )
    with pytest.raises(TransientProviderError):
        await _run_loop(
            session=session, system="s", kickoff="k", artifact_path=tmp_path,
            node_label="generate_frontend", skipped_steps=[],
        )
    assert session._llm.code_stream.call_count == 2


async def test_read_text_file_paths_are_relative_to_the_artifact_folder(tmp_path: Path, monkeypatch):
    import anton.core.tools.tool_handlers as tool_handlers
    from anton.core.tools.registry import ToolOutcome

    seen: list[dict] = []

    async def fake_read(session, tc_input, *, display_root=None):
        seen.append({**tc_input, "display_root": display_root})
        return ToolOutcome(content="text", ok=True)

    monkeypatch.setattr(tool_handlers, "handle_read_text_file", fake_read)
    (tmp_path / "index.html").write_text("<html>")
    first_input = {"path": "index.html", "line_numbers": True}
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._llm.plan_stream = _stream_mock(
        _resp([
            ToolCall(id="1", name="read_text_file", input=first_input),
            ToolCall(id="2", name="read_text_file", input={"path": "/index.html"}),
            ToolCall(id="3", name="read_text_file", input={"path": "/etc/hosts"}),
            ToolCall(id="4", name="finish", input={"summary": "ok"}),
        ])
    )
    result = await _run_loop(
        session=session, system="s", kickoff="k", artifact_path=tmp_path,
        require_files=False, node_label="generate_frontend", skipped_steps=[],
    )
    assert isinstance(result, dict)
    assert [call["path"] for call in seen] == [
        str(tmp_path / "index.html"), str(tmp_path / "index.html"), "/etc/hosts",
    ]
    assert all(call["line_numbers"] is False for call in seen)
    assert all(call["display_root"] == tmp_path for call in seen)
    # The call's input already sits in the history; it must not be rewritten.
    assert first_input == {"path": "index.html", "line_numbers": True}


async def test_a_binary_file_is_refused_without_ending_the_run(tmp_path: Path):
    """The old reader raised UnicodeDecodeError here and the whole generation
    died; the refusal must come back as a tool result the next round sees."""
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
    content = await _read_result_through_the_loop(tmp_path, "logo.png")
    assert "not a UTF-8 text file" in content, content


async def test_an_unresolvable_path_is_reported_without_ending_the_run(tmp_path: Path):
    """`expanduser` raises for an unknown `~user`; that must reach the model
    as a tool result, not end the generation."""
    content = await _read_result_through_the_loop(tmp_path, "~nosuchuser_xyz/a")
    assert "invalid path" in content, content


async def test_a_saved_key_in_a_read_file_reaches_the_builder_as_its_marker(tmp_path: Path, monkeypatch):
    """The main loop's filter for read_text_file results runs here too."""
    key = "mdb_dI2OzIgO.5t7QUxqGPdgrdg2wNwvFFDTUHPyYUZRH"
    monkeypatch.setenv("ANTON_MINDS_API_KEY", key)
    (tmp_path / "config.js").write_text(f'const KEY = "{key}";\n')
    content = await _read_result_through_the_loop(tmp_path, "config.js")
    assert key not in content
    assert "[ANTON_MINDS_API_KEY]" in content


async def test_the_builder_reads_its_own_ids_as_written(tmp_path: Path):
    """`task-` and `risk-` ids are words, not `sk-` keys."""
    line = '<div id="task-completion-rate-chart" class="risk-assessment-summary-panel"></div>'
    (tmp_path / "index.html").write_text(line + "\n")
    content = await _read_result_through_the_loop(tmp_path, "index.html")
    assert line in content, content


async def _read_result_through_the_loop(tmp_path: Path, path: str) -> str:
    """Run one `read_text_file` call through the write loop; return its tool result."""
    from types import SimpleNamespace

    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._workspace = SimpleNamespace(base=tmp_path, artifacts_dir=tmp_path)
    session._skill_drafts_root = None
    captured: list[list[dict]] = []

    def _finish(**kw):
        captured.append(list(kw["messages"]))
        return _one_event_stream(_resp([ToolCall(id="2", name="finish", input={"summary": "ok"})]))

    session._llm.plan_stream = _stream_mock(
        _resp([ToolCall(id="1", name="read_text_file", input={"path": path})])
    )
    session._llm.code_stream = Mock(side_effect=_finish)
    result = await _run_loop(
        session=session, system="s", kickoff="k", artifact_path=tmp_path,
        require_files=False, node_label="generate_frontend", skipped_steps=[],
    )
    assert isinstance(result, dict)
    tool_results = [
        str(block.get("content"))
        for message in captured[0]
        if message["role"] == "user" and isinstance(message["content"], list)
        for block in message["content"]
        if isinstance(block, dict) and block.get("type") == "tool_result"
    ]
    assert len(tool_results) == 1, tool_results
    return tool_results[0]


async def test_the_read_header_names_the_file_relative_to_the_artifact_folder(tmp_path: Path):
    """The generator must never see the absolute folder path in a header, or it
    may copy it into `write_file`."""
    (tmp_path / "index.html").write_text("<html>\n</html>\n", encoding="utf-8")
    content = await _read_result_through_the_loop(tmp_path, "index.html")
    assert content.splitlines()[0].startswith("index.html — lines"), content
    assert str(tmp_path) not in content.splitlines()[0]


async def test_the_file_text_below_the_header_is_left_unchanged(tmp_path: Path):
    """Only the header names the file relative to the folder; file text that
    contains the artifact path is data and must reach the generator as written."""
    body = f"const root = '{tmp_path}/data.json';\n"
    (tmp_path / "index.html").write_text(body, encoding="utf-8")
    content = await _read_result_through_the_loop(tmp_path, "index.html")
    header, rest = content.split("\n", 1)
    assert header.startswith("index.html — lines"), content
    assert f"{tmp_path}/data.json" in rest, content


async def test_a_read_error_names_the_file_relative_to_the_artifact_folder(tmp_path: Path):
    content = await _read_result_through_the_loop(tmp_path, "missing.html")
    assert content.startswith("Error: file not found: missing.html"), content


async def test_a_slash_path_is_read_in_the_folder_even_before_it_exists(tmp_path: Path):
    """`write_file` reads "/static/app.js" as the folder's `static/app.js`; a
    read of the same path must agree, and report a missing file as missing,
    not as a file outside the project."""
    content = await _read_result_through_the_loop(tmp_path, "/static/app.js")
    assert content.startswith("Error: file not found: static/app.js"), content


async def test_run_loop_marks_a_cell_the_runtime_reported_as_failed(tmp_path: Path, monkeypatch):
    import anton.core.tools.tool_handlers as tool_handlers
    from anton.core.tools.registry import ToolOutcome

    failed = ToolOutcome(content="HTTPError: 401 Unauthorized", ok=False)
    monkeypatch.setattr(tool_handlers, "handle_scratchpad", AsyncMock(return_value=failed))
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._llm.plan_stream = _stream_mock(_resp([
        ToolCall(id="1", name="scratchpad", input={"action": "exec", "name": "pad", "code": "get('/sites')"}),
        ToolCall(id="2", name="finish", input={"summary": "tried"}),
    ]))
    result = await _run_loop(
        session=session, system="s", kickoff="k",
        artifact_path=tmp_path, require_files=False, node_label="fetch_data_sample", skipped_steps=[],
    )
    assert result["scratchpad_execs"][0]["ok"] is False


async def test_a_fetch_that_ends_in_prose_keeps_the_cells_it_ran(tmp_path: Path, monkeypatch):
    import anton.core.tools.tool_handlers as tool_handlers

    monkeypatch.setattr(tool_handlers, "handle_scratchpad", AsyncMock(return_value="cell 1 ok: 13 rows"))
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._llm.plan_stream = _stream_mock(_resp([
        ToolCall(id="1", name="scratchpad", input={"action": "exec", "name": "pad", "code": "rows = get('/sites')"}),
    ]))
    session._llm.code_stream = _stream_mock(_resp([], body="Fetched 13 site rows into `rows`."))
    result = await _run_loop(
        session=session, system="s", kickoff="k",
        artifact_path=tmp_path, require_files=False, node_label="fetch_data_sample", skipped_steps=[],
    )
    assert isinstance(result, dict)
    assert result["finished"] is False
    assert result["summary"] == "Fetched 13 site rows into `rows`."
    assert result["scratchpad_execs"][0]["code"] == "rows = get('/sites')"


async def test_a_writer_that_ends_in_prose_still_fails(tmp_path: Path):
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._llm.plan_stream = _stream_mock(_resp([], body="I would write the page now."))
    result = await _run_loop(
        session=session, system="s", kickoff="k",
        artifact_path=tmp_path, node_label="generate_frontend", skipped_steps=[],
    )
    assert isinstance(result, str)
    assert "generator stopped without writing files" in result
