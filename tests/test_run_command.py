"""The `run_command` tool: its input, the cell it sends, and what that cell does on a real pad."""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from anton.core.backends.local import LocalScratchpadRuntime
from anton.core.tools import tool_handlers
from anton.core.tools.registry import ToolOutcome
from anton.core.tools.run_command import (
    DEFAULT_PAD,
    DEFAULT_TIMEOUT_S,
    MAX_TIMEOUT_S,
    RUN_COMMAND_TOOL,
    command_cell,
    handle_run_command,
)
from anton.core.utils.write_check import find_cell_writes, snapshot_project_files

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell commands")


def _session(*, seen: set[str] | None = None, persisted: set[str] | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        _agent_scratchpad_names=seen,
        _scratchpads=MagicMock(agent_pads=MagicMock(return_value=persisted or set())),
    )


async def _sent(monkeypatch, tc_input: dict, session: SimpleNamespace | None = None) -> dict:
    """The scratchpad call `run_command` makes for `tc_input`."""
    scratchpad = AsyncMock(return_value=ToolOutcome(content="ran", ok=True))
    monkeypatch.setattr(tool_handlers, "handle_scratchpad", scratchpad)
    outcome = await handle_run_command(session or _session(), tc_input)
    assert outcome.content == "ran"
    (call,) = scratchpad.await_args_list
    return call.args[1]


@pytest.mark.parametrize(
    "tc_input",
    [
        {},
        {"command": ""},
        {"command": "   \n"},
        {"command": None},
        {"command": ["ls", "-la"]},
        {"command": "ls", "cwd": 3},
        {"command": "ls", "timeout_s": "soon"},
        {"command": "ls", "timeout_s": True},
        {"command": "ls", "timeout_s": float("inf")},
    ],
)
async def test_bad_input_is_refused_and_nothing_runs(monkeypatch, tc_input):
    scratchpad = AsyncMock()
    monkeypatch.setattr(tool_handlers, "handle_scratchpad", scratchpad)
    outcome = await handle_run_command(_session(), tc_input)
    assert isinstance(outcome, ToolOutcome) and not outcome.ok
    assert outcome.content.startswith("Not run: ")
    scratchpad.assert_not_awaited()


async def test_the_command_runs_as_an_exec_cell_with_the_cells_budget_above_its_own(monkeypatch):
    sent = await _sent(monkeypatch, {"command": "git status --short", "timeout_s": 90})
    assert sent["action"] == "exec"
    assert sent["estimated_execution_time_seconds"] == 90
    assert sent["one_line_description"] == "Run: git status --short"
    compile(sent["code"], "cell", "exec")


@pytest.mark.parametrize(
    ("given", "used"),
    [(None, DEFAULT_TIMEOUT_S), (5, 5), ("12", 12), (2.9, 2), (0, 1), (-4, 1), (10**9, MAX_TIMEOUT_S)],
)
async def test_the_timeout_is_whole_seconds_within_the_limits(monkeypatch, given, used):
    tc_input = {"command": "ls"} if given is None else {"command": "ls", "timeout_s": given}
    sent = await _sent(monkeypatch, tc_input)
    assert sent["estimated_execution_time_seconds"] == used


async def test_it_runs_in_a_scratchpad_the_agent_already_has(monkeypatch):
    assert (await _sent(monkeypatch, {"command": "ls"}))["name"] == DEFAULT_PAD
    assert (await _sent(monkeypatch, {"command": "ls"}, _session(seen={"analysis"})))["name"] == "analysis"
    assert (await _sent(monkeypatch, {"command": "ls"}, _session(persisted={"earlier"})))["name"] == "earlier"


def test_the_tool_asks_only_for_the_command():
    assert RUN_COMMAND_TOOL.name == "run_command"
    assert RUN_COMMAND_TOOL.input_schema["required"] == ["command"]


@pytest.mark.parametrize(
    ("command", "held"),
    [
        ("git status --short", False),
        ("ls -la | wc -l", False),
        ("rm -rf build", True),
        ("mv data.csv moved.csv", True),
    ],
)
def test_the_write_check_reads_the_command_in_the_cell(tmp_path: Path, command: str, held: bool):
    (tmp_path / "data.csv").write_text("a,b\n")
    (tmp_path / "build").mkdir()
    snap = snapshot_project_files(root=tmp_path, label="project", taken_at=time.time() + 60)
    writes = find_cell_writes(
        code=command_cell(command=command, cwd=None, timeout_s=60), earlier=(), snapshots=(snap,), swaps=True,
    )
    assert writes.needs_approval() is held


def test_a_command_with_quotes_braces_and_newlines_is_one_literal_in_the_cell():
    command = "echo \"{a}\" '''b''' \\\n && printf '%s\\n' \"c\""
    code = command_cell(command=command, cwd="/tmp/x y", timeout_s=3)
    assert repr(command) in code and repr("/tmp/x y") in code
    compile(code, "cell", "exec")


async def _run(tmp_path: Path, *cells: str):
    pad = LocalScratchpadRuntime(
        "main", coding_provider="anthropic", coding_model="", coding_api_key="", coding_base_url="",
        workspace_path=tmp_path, _venvs_base=tmp_path / "venvs",
    )
    await pad.start()
    try:
        return [await asyncio.wait_for(pad.execute(code, estimated_seconds=30), timeout=120) for code in cells]
    finally:
        await pad.close()


@pytest.mark.slow
@posix_only
async def test_a_command_prints_both_streams_and_its_exit_code(tmp_path: Path):
    ok, failed = await _run(
        tmp_path,
        command_cell(command="echo out; echo err >&2", cwd=None, timeout_s=20),
        command_cell(command="echo before; exit 3", cwd=None, timeout_s=20),
    )
    assert ok.error is None and failed.error is None
    assert {"out", "err", "[exit code: 0]"} <= set(ok.stdout.split("\n"))
    assert {"before", "[exit code: 3]"} <= set(failed.stdout.split("\n"))


@pytest.mark.slow
@posix_only
async def test_a_command_runs_in_the_folder_it_names_and_reads_nothing_from_stdin(tmp_path: Path):
    sub = tmp_path / "sub dir"
    sub.mkdir()
    (cell,) = await _run(tmp_path, command_cell(command="pwd; cat; echo read-done", cwd=str(sub), timeout_s=20))
    lines = cell.stdout.split("\n")
    assert os.path.realpath(lines[0]) == os.path.realpath(sub)
    assert "read-done" in lines and "[exit code: 0]" in lines


@pytest.mark.slow
@posix_only
async def test_a_command_past_its_timeout_is_stopped_with_the_programs_it_started(tmp_path: Path):
    pid_file = tmp_path / "child.pid"
    command = f"echo started; (sleep 300 & echo $! > {pid_file}; wait)"
    began = time.monotonic()
    (cell,) = await _run(tmp_path, command_cell(command=command, cwd=None, timeout_s=2))
    assert time.monotonic() - began < 60
    assert cell.error is None, cell
    assert "started" in cell.stdout.split("\n")
    assert "[timed out after 2 s and was stopped]" in cell.stdout
    child = int(pid_file.read_text())
    for _ in range(50):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        await asyncio.sleep(0.1)
    else:
        os.kill(child, 9)
        pytest.fail("the command's child outlived the stop")


@pytest.mark.slow
@posix_only
async def test_a_command_that_leaves_a_program_running_does_not_hold_the_cell(tmp_path: Path):
    began = time.monotonic()
    (cell,) = await _run(tmp_path, command_cell(command="sleep 30 & echo launched", cwd=None, timeout_s=20))
    assert time.monotonic() - began < 20
    assert {"launched", "[exit code: 0]"} <= set(cell.stdout.split("\n"))


@pytest.mark.slow
@posix_only
async def test_a_command_leaves_no_names_behind_for_later_cells(tmp_path: Path):
    _, names = await _run(
        tmp_path,
        command_cell(command="true", cwd=None, timeout_s=20),
        "print(sorted(n for n in globals() if 'anton_run_command' in n))",
    )
    assert names.stdout.strip() == "[]"


class _FakeAsyncIter:
    def __init__(self, items):
        self._items = list(items)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._items:
            raise StopAsyncIteration
        return self._items.pop(0)


async def test_a_turn_that_calls_run_command_runs_the_cell_and_gets_its_output(tmp_path: Path):
    from anton.core.backends.base import Cell
    from anton.core.llm.provider import LLMResponse, StreamComplete, ToolCall, Usage
    from anton.core.session import ChatSession, ChatSessionConfig, _VerifierVerdict
    from tests.conftest import make_mock_llm

    ran: list[str] = []

    class _Pad:
        cells: list = []

        async def execute(self, code, **kwargs):
            ran.append(code)
            return Cell(code=code, stdout="On branch main\n\n[exit code: 0]\n", stderr="", error=None)

    def reply(text: str, tool_input: dict | None = None) -> LLMResponse:
        return LLMResponse(
            content=text,
            tool_calls=[ToolCall(id="tc_1", name="run_command", input=tool_input)] if tool_input else [],
            usage=Usage(input_tokens=10, output_tokens=20),
            stop_reason="tool_use" if tool_input else "end_turn",
        )

    workspace = MagicMock(base=tmp_path)
    workspace.artifacts_dir = tmp_path / "artifacts"
    llm = make_mock_llm()
    llm.generate_object_code = AsyncMock(return_value=_VerifierVerdict(status="COMPLETE", reason="done"))
    replies = [reply("Checking.", {"command": "git status"}), reply("Done.")]
    llm.plan_stream = lambda **kw: _FakeAsyncIter([StreamComplete(response=replies.pop(0))])
    session = ChatSession(ChatSessionConfig(llm_client=llm, workspace=workspace))
    session._scratchpads.get_or_create = AsyncMock(return_value=_Pad())
    try:
        async for _ in session.turn_stream("what changed?"):
            pass
    finally:
        await session.close()

    assert len(ran) == 1 and repr("git status") in ran[0]
    results = [
        block["content"]
        for message in session.history if message["role"] == "user" and isinstance(message["content"], list)
        for block in message["content"] if block.get("type") == "tool_result"
    ]
    assert len(results) == 1 and "On branch main" in str(results[0]) and "[exit code: 0]" in str(results[0])
