"""The desktop sandbox's note reaches the model with the cell's result.

Without it a refused file reads as a bare "Operation not permitted", which on
a Mac is also what a privacy block says, and the agent sent people to system
settings that can't help. The real runs start cells under the macOS Seatbelt
profile and read the result where the model reads it: the exec tool's outcome
and the streaming turn's tool result.
"""

from __future__ import annotations

import json

import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from anton.core.backends.base import Cell
from anton.core.backends.seatbelt import (
    OTHER_PROJECT_NOTE,
    _quoted,
    WRITE_REFUSED_NOTE,
    SeatbeltSandbox,
)
from anton.core.backends.user_text import UserText, shown_note
from anton.core.llm.provider import LLMResponse, StreamComplete, ToolCall, Usage
from anton.core.utils.scratchpad import cell_result_for_model, format_cell_result
from tests.conftest import make_mock_llm


def _shown(path) -> str:
    """How a note names a path; pinned by the hard-coded cases in test_seatbelt.py."""
    return _quoted(path)

darwin = pytest.mark.skipif(sys.platform != "darwin", reason="Seatbelt is macOS only")

#: cowork-server's split of a cell result into its labeled parts
#: (cowork/harnesses/anton_harness/stream_formatter.py, _CELL_RESULT_PART).
_COWORK_SERVER_PARTS = re.compile(r"^\[(?:output|logs|stderr|shown to user|error|artifact lint|live app)\]\n", re.MULTILINE)


@pytest.fixture
def layout(tmp_path: Path) -> SimpleNamespace:
    """A stand-in Cowork home with this chat's project and a sibling project holding a file."""
    home = tmp_path / "cowork-home"
    project, sibling = home / "projects" / "a", home / "projects" / "b"
    documents = tmp_path / "documents"
    for folder in (project, sibling, documents):
        folder.mkdir(parents=True)
    (sibling / "contacts.csv").write_text("name\nx\n")
    sandbox = SeatbeltSandbox(project_dir=project, private_dir=tmp_path / "private", denied_roots=(home,))
    return SimpleNamespace(
        project=project, sibling_file=sibling / "contacts.csv", outside=documents / "out.csv", sandbox=sandbox,
    )


def _refused(path: Path) -> str:
    return f"PermissionError: [Errno 1] Operation not permitted: {str(path)!r}"


def _replayed_output(result: str) -> str:
    """What cowork-server replays as the cell's printed output: the [output] part alone."""
    printed = result[len("[output]\n"):] if result.startswith("[output]\n") else ""
    following = _COWORK_SERVER_PARTS.search(printed)
    return printed[:following.start()] if following else printed


# ── the result text ──────────────────────────────────────────────────────────


def test_a_raised_refusal_gets_the_note_after_the_error(layout):
    cell = Cell(code="x", stdout="", stderr="", error=_refused(layout.sibling_file))
    result = cell_result_for_model(cell, SimpleNamespace(seatbelt_sandbox=layout.sandbox))
    note = OTHER_PROJECT_NOTE.format(path=_shown(str(layout.sibling_file)))
    assert result == f"{format_cell_result(cell)}\n{note}"
    assert result.startswith("[error]\n")


def test_a_caught_refusal_gets_the_note_outside_the_printed_output(layout):
    printed = f"caught: [Errno 1] Operation not permitted: {str(layout.sibling_file)!r}\n"
    cell = Cell(code="x", stdout=printed, stderr="", error=None)
    result = cell_result_for_model(cell, SimpleNamespace(seatbelt_sandbox=layout.sandbox))
    note = OTHER_PROJECT_NOTE.format(path=_shown(str(layout.sibling_file)))
    assert result.endswith(f"\n[logs]\n{note}")
    assert note not in _replayed_output(result)
    # A blank line before the next part is how format_cell_result joins any two parts.
    assert _replayed_output(result).rstrip("\n") == _replayed_output(format_cell_result(cell)).rstrip("\n")


def test_a_refused_write_gets_its_note_in_the_last_part(layout):
    cell = Cell(code="x", stdout="done reading\n", stderr="warn\n", error=_refused(layout.outside))
    result = cell_result_for_model(cell, SimpleNamespace(seatbelt_sandbox=layout.sandbox))
    note = WRITE_REFUSED_NOTE.format(path=_shown(str(layout.outside)), project=_shown(layout.sandbox.project_dir))
    assert result == f"{format_cell_result(cell)}\n{note}"
    labels = [m.group(0) for m in _COWORK_SERVER_PARTS.finditer(result)]
    assert labels == ["[output]\n", "[stderr]\n", "[error]\n"]


def _shown_part(text: str, *, failed: bool = False) -> tuple[list[UserText], str]:
    texts = [UserText(text, "text", len(text))]
    return texts, shown_note(texts, failed=failed)


@pytest.mark.parametrize("shown", ["rows", "[error]\nrows"], ids=["plain", "holds-a-label"])
@pytest.mark.parametrize("printed_on", ["stdout", "stderr"])
def test_the_note_stays_out_of_the_text_shown_to_the_user(layout, printed_on, shown):
    """In that part, the model would take the note for text the user already read."""
    caught = f"caught: [Errno 1] Operation not permitted: {str(layout.sibling_file)!r}\n"
    cell = Cell(**{"code": "x", "stdout": "", "stderr": "", "error": None, printed_on: caught})
    texts, about_shown = _shown_part(shown)
    result = cell_result_for_model(cell, SimpleNamespace(seatbelt_sandbox=layout.sandbox), user_texts=texts)
    note = OTHER_PROJECT_NOTE.format(path=_shown(str(layout.sibling_file)))
    assert result == f"{format_cell_result(cell, shown_to_user=about_shown)}\n[logs]\n{note}"


def test_a_raised_refusal_keeps_the_shown_text_and_ends_with_the_note(layout):
    cell = Cell(code="x", stdout="", stderr="", error=_refused(layout.sibling_file))
    texts, about_shown = _shown_part("rows", failed=True)
    result = cell_result_for_model(cell, SimpleNamespace(seatbelt_sandbox=layout.sandbox), user_texts=texts)
    note = OTHER_PROJECT_NOTE.format(path=_shown(str(layout.sibling_file)))
    assert result == f"[shown to user]\n{about_shown}\n[error]\n{cell.error}\n{note}"


def test_a_refusal_only_the_user_was_shown_gets_the_note(layout):
    """The refusal sits where the model's excerpt of a long text leaves it out."""
    refused = f"cat: {layout.sibling_file}: Operation not permitted"
    texts, about_shown = _shown_part("\n".join(["row"] * 400 + [refused] + ["row"] * 400))
    assert refused not in about_shown
    cell = Cell(code="x", stdout="", stderr="", error=None)
    result = cell_result_for_model(cell, SimpleNamespace(seatbelt_sandbox=layout.sandbox), user_texts=texts)
    note = OTHER_PROJECT_NOTE.format(path=_shown(str(layout.sibling_file)))
    assert result.endswith(f"\n[logs]\n{note}")


def test_a_name_with_a_lone_surrogate_gets_a_note_the_provider_can_send(layout):
    """A name from non-UTF-8 bytes decodes to a lone surrogate; raw in the note, no JSON body can carry it."""
    refused = layout.sibling_file.parent / "caf\udce9.csv"
    cell = Cell(code="x", stdout="", stderr="", error=_refused(refused))
    result = cell_result_for_model(cell, SimpleNamespace(seatbelt_sandbox=layout.sandbox))
    assert "caf\\udce9.csv" in result.split("[error]\n", 1)[1].splitlines()[-1]
    json.dumps({"content": result}, ensure_ascii=False).encode("utf-8")


@pytest.mark.parametrize("pad", [SimpleNamespace(), MagicMock(), SimpleNamespace(seatbelt_sandbox=None)],
                         ids=["no-attribute", "mock", "none"])
def test_a_pad_without_the_desktop_sandbox_gets_the_result_unchanged(layout, pad):
    cell = Cell(code="x", stdout="", stderr="", error=_refused(layout.sibling_file))
    assert cell_result_for_model(cell, pad) == format_cell_result(cell)


@pytest.mark.parametrize("error", ["ValueError: bad", "PermissionError: [Errno 1] Operation not permitted: 'b.csv'"],
                         ids=["no-refusal", "relative-path"])
def test_a_result_with_no_refused_absolute_path_is_unchanged(layout, error):
    cell = Cell(code="x", stdout="", stderr="", error=error)
    assert cell_result_for_model(cell, SimpleNamespace(seatbelt_sandbox=layout.sandbox)) == format_cell_result(cell)


# ── real runs on macOS, read where the model reads them ──────────────────────


def _opens_the_sibling_file(layout) -> str:
    return f"open({str(layout.sibling_file)!r}).read()"


async def _sandboxed_pad(layout):
    from anton.core.backends.local import LocalScratchpadRuntime

    pad = LocalScratchpadRuntime(
        "main", coding_provider="openai", coding_model="", coding_api_key="", coding_base_url="",
        workspace_path=layout.project, seatbelt_sandbox=layout.sandbox,
    )
    await pad.start()
    return pad


def _shows_the_refusal(layout) -> str:
    return f"try:\n    {_opens_the_sibling_file(layout)}\nexcept OSError as e:\n    print_to_user(f'Could not read it: {{e}}')"


def _session(tmp_path: Path, llm=None, **config):
    from anton.core.session import ChatSession, ChatSessionConfig

    workspace = MagicMock(base=tmp_path)
    workspace.artifacts_dir = tmp_path / "artifacts"
    return ChatSession(ChatSessionConfig(llm_client=llm or make_mock_llm(), workspace=workspace, **config))


@darwin
async def test_the_exec_tool_hands_the_model_the_note(layout, tmp_path):
    from anton.core.tools.tool_handlers import handle_scratchpad

    session = _session(tmp_path)
    pad = await _sandboxed_pad(layout)
    session._scratchpads.get_or_create = AsyncMock(return_value=pad)
    try:
        outcome = await handle_scratchpad(
            session, {"action": "exec", "name": "main", "code": _opens_the_sibling_file(layout)}
        )
    finally:
        await pad.close()
        await session.close()
    content = outcome.content if hasattr(outcome, "content") else str(outcome)
    assert "Operation not permitted" in content
    assert OTHER_PROJECT_NOTE.format(path=_shown(str(layout.sibling_file))) in content


@darwin
@pytest.mark.parametrize("code", [_opens_the_sibling_file, _shows_the_refusal], ids=["raised", "shown-to-the-user"])
async def test_the_streaming_turn_hands_the_model_the_note(layout, tmp_path, code):
    """The inline exec in `turn_stream` is the path desktop runs."""
    from anton.core.session import _VerifierVerdict

    llm = make_mock_llm()
    llm.generate_object_code = AsyncMock(return_value=_VerifierVerdict(status="COMPLETE", reason="done"))
    exec_call = LLMResponse(
        content="reading it",
        tool_calls=[ToolCall(id="tc_read", name="scratchpad",
                             input={"action": "exec", "name": "main", "code": code(layout)})],
        usage=Usage(input_tokens=1, output_tokens=1),
        stop_reason="tool_use",
    )
    done = LLMResponse(content="done", tool_calls=[], usage=Usage(input_tokens=1, output_tokens=1),
                       stop_reason="end_turn")
    responses = iter([exec_call])
    tool_results: list[str] = []

    def plan_stream(**kwargs):
        for message in kwargs.get("messages") or []:
            for block in message.get("content") if isinstance(message.get("content"), list) else []:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    tool_results.append(str(block.get("content")))

        async def gen():
            yield StreamComplete(response=next(responses, done))
        return gen()

    llm.plan_stream = plan_stream
    session = _session(tmp_path, llm, tool_messages=True)
    pad = await _sandboxed_pad(layout)
    session._scratchpads.get_or_create = AsyncMock(return_value=pad)
    try:
        async for _ in session.turn_stream("read the contacts"):
            pass
    finally:
        await pad.close()
        await session.close()
    note = OTHER_PROJECT_NOTE.format(path=_shown(str(layout.sibling_file)))
    assert tool_results, "the model never got the cell's result"
    assert "Operation not permitted" in tool_results[0]
    assert note in tool_results[0]
