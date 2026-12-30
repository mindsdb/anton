"""The write protocol: `write_file(path, content)`.

A file written from a cut-off argument is worse than no file, because nothing
downstream can tell. Every refusal here says that nothing was written, and a
`finish` in the same reply as a refused write is refused too.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from anton.core.llm.provider import LLMResponse, StreamComplete, ToolCall, Usage
from anton.core.tools.generate_artifact import sub_tools
from anton.core.tools.generate_artifact.engine import (
    _FINISH_REFUSED_WRITE_FAILED_MSG,
    _WRITE_SKIPPED_AFTER_FAILED_MSG,
    _WRITE_CUT_OFF_MSG,
    _WRITE_MALFORMED_MSG,
    _WRITE_NO_CONTENT_MSG,
    _run_loop,
)


def _write(call_id: str, path: str, content=None, *, mode=None, repaired=False, parse_error=None) -> ToolCall:
    inp = {"path": path}
    if content is not None:
        inp["content"] = content
    if mode is not None:
        inp["mode"] = mode
    return ToolCall(id=call_id, name="write_file", input=inp, repaired=repaired, parse_error=parse_error)


def _finish(call_id: str = "f") -> ToolCall:
    return ToolCall(id=call_id, name="finish", input={"summary": "done"})


def _resp(*calls, stop_reason: str = "tool_use") -> LLMResponse:
    return LLMResponse(content="", tool_calls=list(calls), usage=Usage(input_tokens=1, output_tokens=1),
                       stop_reason=stop_reason)


async def _one(response):
    yield StreamComplete(response=response)


async def _drive(tmp_path: Path, *responses):
    """Run the loop over a fixed sequence of replies; return the result and the shared history."""
    it = iter(responses)
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._llm.plan_stream = Mock(side_effect=lambda **k: _one(next(it)))
    session._llm.code_stream = Mock(side_effect=lambda **k: _one(next(it)))
    result = await _run_loop(
        session=session, system="s", kickoff="k", artifact_path=tmp_path,
        require_files=False, node_label="generate_frontend", skipped_steps=[],
    )
    calls = session._llm.code_stream.call_args_list or session._llm.plan_stream.call_args_list
    return result, calls[-1].kwargs["messages"]


def _answer(history, call_id: str) -> str:
    for message in history:
        if message["role"] == "user" and isinstance(message["content"], list):
            for block in message["content"]:
                if block.get("type") == "tool_result" and block.get("tool_use_id") == call_id:
                    return block["content"]
    raise AssertionError(f"no tool_result for {call_id}")


def test_the_schema_requires_content():
    schema = sub_tools.WRITE_FILE_SCHEMA["input_schema"]
    assert schema["required"] == ["path", "content"]
    assert schema["properties"]["content"]["type"] == "string"
    assert "ANTON_FILE" not in sub_tools.WRITE_FILE_SCHEMA["description"]


async def test_content_reaches_disk(tmp_path: Path):
    result, _ = await _drive(tmp_path, _resp(_write("w", "index.html", "<html></html>")), _resp(_finish()))
    assert result["files_written"] == ["index.html"]
    assert (tmp_path / "index.html").read_text(encoding="utf-8") == "<html></html>"


async def test_append_mode_adds_a_part(tmp_path: Path):
    await _drive(
        tmp_path,
        _resp(_write("w1", "index.html", "<head>")),
        _resp(_write("w2", "index.html", "<body></body>", mode="a")),
        _resp(_finish()),
    )
    assert (tmp_path / "index.html").read_text(encoding="utf-8") == "<head><body></body>"


@pytest.mark.parametrize("content", [None, "", "  \n\t", 5])
async def test_missing_or_blank_content_writes_nothing(tmp_path: Path, content):
    call = _write("w", "index.html", content)
    result, history = await _drive(tmp_path, _resp(call), _resp(_finish()))
    assert result["files_written"] == []
    assert not (tmp_path / "index.html").exists()
    assert _answer(history, "w") == _WRITE_NO_CONTENT_MSG


async def test_a_cut_off_call_asks_for_a_shorter_part(tmp_path: Path):
    cut = _write("w", "index.html", "<head></head><body><div", repaired=True)
    result, history = await _drive(tmp_path, _resp(cut, stop_reason="length"), _resp(_finish()))
    assert result["files_written"] == []
    assert not (tmp_path / "index.html").exists()
    advice = _answer(history, "w")
    assert advice == _WRITE_CUT_OFF_MSG
    assert "nothing was written" in advice and "SHORTER" in advice and "NEXT REPLY" in advice


@pytest.mark.parametrize("content", [None, "", "  \n", 5])
async def test_a_truncated_reply_without_content_asks_for_a_shorter_part(tmp_path: Path, content):
    """The cut came before the first argument fragment: re-sending the same
    size would be cut again, so the advice is the shorter-part one."""
    call = _write("w", "index.html", content)
    result, history = await _drive(tmp_path, _resp(call, stop_reason="length"), _resp(_finish()))
    assert result["files_written"] == []
    assert _answer(history, "w") == _WRITE_CUT_OFF_MSG


async def test_a_cut_off_call_that_could_not_be_parsed_gets_the_same_advice(tmp_path: Path):
    cut = ToolCall(id="w", name="write_file", input={}, parse_error="Unterminated string")
    _, history = await _drive(tmp_path, _resp(cut, stop_reason="length"), _resp(_finish()))
    assert _answer(history, "w") == _WRITE_CUT_OFF_MSG


async def test_a_repaired_call_is_refused_without_any_truncation_signal(tmp_path: Path):
    """A provider without usage or finish_reason: `repaired` alone means the
    reply was cut mid-value, so the advice is to send a shorter part, not to
    re-send the same size."""
    cut = _write("w", "index.html", "<head>", repaired=True)
    result, history = await _drive(tmp_path, _resp(cut), _resp(_finish()))
    assert result["files_written"] == []
    assert _answer(history, "w") == _WRITE_CUT_OFF_MSG


async def test_a_parse_error_without_a_truncation_signal_is_called_malformed(tmp_path: Path):
    bad = ToolCall(id="w", name="write_file", input={}, parse_error="Expecting value")
    _, history = await _drive(tmp_path, _resp(bad), _resp(_finish()))
    assert _answer(history, "w") == _WRITE_MALFORMED_MSG


async def test_a_repaired_call_that_is_not_last_is_refused(tmp_path: Path):
    result, history = await _drive(
        tmp_path,
        _resp(_write("w1", "a.html", "<head>", repaired=True), _write("w2", "b.html", "<p>b</p>")),
        _resp(_finish()),
    )
    assert result["files_written"] == []
    assert not (tmp_path / "a.html").exists()
    assert _answer(history, "w1") == _WRITE_CUT_OFF_MSG
    assert _answer(history, "w2") == _WRITE_SKIPPED_AFTER_FAILED_MSG


async def test_an_append_after_a_refused_part_in_one_reply_is_not_run(tmp_path: Path):
    _, history = await _drive(
        tmp_path,
        _resp(_write("w1", "index.html", "<head>")),
        _resp(_write("w2", "index.html", "", mode="a"), _write("w3", "index.html", "<body>", mode="a")),
        _resp(_finish()),
    )
    assert (tmp_path / "index.html").read_text(encoding="utf-8") == "<head>"
    assert _answer(history, "w2") == _WRITE_NO_CONTENT_MSG
    assert _answer(history, "w3") == _WRITE_SKIPPED_AFTER_FAILED_MSG


async def test_an_append_after_a_failed_write_in_one_reply_is_not_run(tmp_path: Path):
    _, history = await _drive(
        tmp_path,
        _resp(_write("w1", "index.html", "<head>")),
        _resp(
            _write("w2", "index.html", "<x>", mode="bogus"),
            _write("w3", "index.html", "<body>", mode="a"),
        ),
        _resp(_finish()),
    )
    assert (tmp_path / "index.html").read_text(encoding="utf-8") == "<head>"
    assert _answer(history, "w3") == _WRITE_SKIPPED_AFTER_FAILED_MSG


async def test_a_complete_call_in_a_capped_reply_is_written(tmp_path: Path):
    result, _ = await _drive(
        tmp_path, _resp(_write("w", "index.html", "<html></html>"), stop_reason="length"), _resp(_finish())
    )
    assert result["files_written"] == ["index.html"]


async def test_two_writes_in_one_reply_run_in_order(tmp_path: Path):
    result, _ = await _drive(
        tmp_path,
        _resp(_write("w1", "index.html", "<head>"), _write("w2", "index.html", "<body>", mode="a")),
        _resp(_finish()),
    )
    assert result["files_written"] == ["index.html"]
    assert (tmp_path / "index.html").read_text(encoding="utf-8") == "<head><body>"


async def test_finish_next_to_a_refused_write_is_refused(tmp_path: Path):
    result, history = await _drive(
        tmp_path,
        _resp(_write("w1", "index.html", "<head>")),
        _resp(_write("w2", "index.html", ""), _finish("f1")),
        _resp(_finish("f2")),
    )
    assert _answer(history, "f1") == _FINISH_REFUSED_WRITE_FAILED_MSG
    assert result["finished"] is True
    assert result["rounds_used"] == 3


async def test_finish_before_a_refused_write_is_refused(tmp_path: Path):
    result, history = await _drive(
        tmp_path,
        _resp(_write("w1", "index.html", "<head>")),
        _resp(_finish("f1"), _write("w2", "index.html", "")),
        _resp(_finish("f2")),
    )
    assert _answer(history, "f1") == _FINISH_REFUSED_WRITE_FAILED_MSG
    assert _answer(history, "w2") == _WRITE_NO_CONTENT_MSG
    assert result["finished"] is True
    assert result["rounds_used"] == 3


async def test_a_reply_with_no_calls_still_ends_the_loop(tmp_path: Path):
    session = AsyncMock()
    session._llm.plan_stream = Mock(side_effect=lambda **k: _one(_resp()))
    result = await _run_loop(
        session=session, system="s", kickoff="k", artifact_path=tmp_path,
        node_label="generate_frontend", skipped_steps=[],
    )
    assert isinstance(result, str) and "stopped without writing files" in result
