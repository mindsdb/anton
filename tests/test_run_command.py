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
from anton.core.backends.manager import ScratchpadManager
from anton.core.tools import tool_handlers
from anton.core.tools.registry import ToolOutcome
from anton.core.tools.run_command import (
    DEFAULT_PAD,
    DEFAULT_TIMEOUT_S,
    MAX_TIMEOUT_S,
    RUN_COMMAND_TOOL,
    command_cell,
    command_of,
    handle_run_command,
)
from anton.core.utils.scratchpad import prepare_scratchpad_exec
from anton.core.utils.write_check import find_cell_writes, snapshot_project_files
from tests.test_scratchpad_observer_dispatch import _fake_session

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
    (call,) = scratchpad.await_args_list
    sent = call.args[1]
    assert outcome.content == f"ran\n[scratchpad: {sent['name']}]"
    return sent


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


async def test_with_several_scratchpads_it_runs_in_the_one_started_last_this_turn(monkeypatch):
    session = _session(seen={"alpha", "zeta"}, persisted={"older"})
    session._scratchpads.pads = {"system-pad": object(), "zeta": object(), "alpha": object()}
    assert (await _sent(monkeypatch, {"command": "ls"}, session))["name"] == "alpha"
    session._scratchpads.pads = {"system-pad": object()}
    assert (await _sent(monkeypatch, {"command": "ls"}, session))["name"] == "alpha"


async def test_a_command_that_did_not_run_names_no_scratchpad(monkeypatch):
    refused = ToolOutcome(content="Not run: the user declined.", ok=True, reason="write_not_approved")
    monkeypatch.setattr(tool_handlers, "handle_scratchpad", AsyncMock(return_value=refused))
    assert await handle_run_command(_session(), {"command": "rm -rf build"}) is refused


async def test_a_command_whose_cell_failed_names_the_scratchpad(monkeypatch):
    killed = ToolOutcome(content="[error]\nCell timed out.", ok=False, reason="timeout")
    monkeypatch.setattr(tool_handlers, "handle_scratchpad", AsyncMock(return_value=killed))
    outcome = await handle_run_command(_session(), {"command": "ls"})
    assert outcome.content == f"[error]\nCell timed out.\n[scratchpad: {DEFAULT_PAD}]"
    assert (outcome.ok, outcome.reason) == (False, "timeout")


async def test_a_result_with_a_screenshot_names_the_scratchpad_after_it(monkeypatch):
    blocks = [{"type": "text", "text": "ran"}, {"type": "image", "source": {}}]
    monkeypatch.setattr(tool_handlers, "handle_scratchpad", AsyncMock(return_value=ToolOutcome(content=blocks, ok=True)))
    outcome = await handle_run_command(_session(), {"command": "ls"})
    assert outcome.content == [*blocks, {"type": "text", "text": f"[scratchpad: {DEFAULT_PAD}]"}]


def _turn(tmp_path: Path) -> MagicMock:
    """A new turn of one conversation: a fresh session and manager over the same project folder."""
    session, pad = _fake_session()
    pad.start = AsyncMock()
    session._scratchpads = ScratchpadManager(
        runtime_factory=lambda **kw: pad,
        coding_provider="", coding_model="", coding_api_key="", coding_base_url="",
        workspace_path=tmp_path, session_id="conv-1",
    )
    return session


async def _challenged(session: MagicMock, name: str) -> bool:
    """Whether the agent's own cell in scratchpad `name` is refused as a second scratchpad."""
    result = await prepare_scratchpad_exec(session, {"action": "exec", "name": name, "code": "print(1)"})
    return isinstance(result, ToolOutcome) and result.reason == "new_scratchpad_challenged"


@pytest.mark.parametrize("next_turn", [False, True])
@pytest.mark.parametrize("first", ["analysis", DEFAULT_PAD])
async def test_after_a_command_the_agents_first_cell_runs_under_any_name(tmp_path: Path, first: str, next_turn: bool):
    session = _turn(tmp_path)
    outcome = await handle_run_command(session, {"command": "ls"})
    assert outcome.content.endswith(f"[scratchpad: {DEFAULT_PAD}]")
    if next_turn:
        session = _turn(tmp_path)
    assert not await _challenged(session, first)
    # That scratchpad is the agent's own, so the next new name is a second one.
    assert await _challenged(session, "report")


async def test_a_command_in_the_agents_own_scratchpad_leaves_it_counted(tmp_path: Path):
    session = _turn(tmp_path)
    assert not await _challenged(session, "analysis")
    outcome = await handle_run_command(session, {"command": "ls"})
    assert outcome.content.endswith("[scratchpad: analysis]")
    assert await _challenged(session, "report")


async def test_the_commands_scratchpad_stays_open_to_the_agent_after_its_own(tmp_path: Path):
    """Cut output waits there in `last_output`, and the one challenge a turn has is kept for a real extra."""
    session = _turn(tmp_path)
    await handle_run_command(session, {"command": "ls"})
    assert not await _challenged(session, "analysis")
    assert not await _challenged(session, DEFAULT_PAD)
    assert await _challenged(session, "report")


async def test_the_timeout_stays_under_the_longest_a_cell_may_run(monkeypatch):
    monkeypatch.setenv("ANTON_CELL_TOTAL_MAX", "100")
    sent = await _sent(monkeypatch, {"command": "ls", "timeout_s": 600})
    assert sent["estimated_execution_time_seconds"] == 70
    assert repr(70) in sent["code"]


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


async def _gone(pid: int) -> None:
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        await asyncio.sleep(0.1)
    os.kill(pid, 9)
    pytest.fail("a program the command started outlived the stop")


#: Reports from inside the pad, before closing it could stop the program too.
_IS_GONE = """import os, time
for _ in range(50):
    try:
        os.kill(int(open({path!r}).read()), 0)
    except ProcessLookupError:
        print("gone")
        break
    time.sleep(0.1)
else:
    print("still running")
"""


@pytest.mark.slow
@posix_only
@pytest.mark.parametrize("command", [
    "echo started; (sleep 300 & echo $! > {pid}; wait)",
    "echo started; (sleep 300 & echo $! > {pid}); sleep 300",
    "echo started; {python} -c 'import os; os.setpgid(0, 0); open(\"{pid}\", \"w\").write(str(os.getpid())); "
    "os.execlp(\"sleep\", \"sleep\", \"300\")'; true",
], ids=["waited for", "left by its parent", "in its own group"])
async def test_a_command_past_its_timeout_is_stopped_with_the_programs_it_started(tmp_path: Path, command: str):
    pid_file = tmp_path / "child.pid"
    began = time.monotonic()
    cell, child = await _run(
        tmp_path,
        command_cell(command=command.format(pid=pid_file, python=sys.executable), cwd=None, timeout_s=2),
        _IS_GONE.format(path=str(pid_file)),
    )
    assert time.monotonic() - began < 60
    assert cell.error is None, cell
    assert "started" in cell.stdout.split("\n")
    assert "[timed out after 2 s and was stopped]" in cell.stdout
    if child.stdout != "gone\n":
        os.kill(int(pid_file.read_text()), 9)
    assert child.stdout == "gone\n"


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
    names = "print(sorted(n for n in globals() if not n.startswith('__')))"
    before, _, _, after = await _run(
        tmp_path,
        names,
        command_cell(command="true", cwd=None, timeout_s=20),
        command_cell(command="true", cwd=str(tmp_path / "missing"), timeout_s=20),
        names,
    )
    assert before.stdout and after.stdout == before.stdout


@pytest.mark.slow
@posix_only
async def test_a_command_in_a_folder_that_is_missing_says_it_could_not_start(tmp_path: Path):
    (cell,) = await _run(tmp_path, command_cell(command="ls", cwd=str(tmp_path / "missing"), timeout_s=20))
    assert cell.error is None, cell
    assert cell.stdout.startswith("[could not start: ")


@pytest.mark.slow
@posix_only
async def test_stopping_the_scratchpad_stops_a_running_command(tmp_path: Path):
    pid_file = tmp_path / "command.pid"
    pad = LocalScratchpadRuntime(
        "main", coding_provider="anthropic", coding_model="", coding_api_key="", coding_base_url="",
        workspace_path=tmp_path, _venvs_base=tmp_path / "venvs",
    )
    await pad.start()
    running = asyncio.create_task(pad.execute(
        command_cell(command=f"echo $$ > {pid_file}; sleep 300", cwd=None, timeout_s=200), estimated_seconds=200,
    ))
    try:
        for _ in range(200):
            if pid_file.exists() and pid_file.read_text().strip():
                break
            await asyncio.sleep(0.05)
        shell = int(pid_file.read_text())
    finally:
        await pad.close()
        running.cancel()
    await _gone(shell)


@pytest.mark.slow
@posix_only
async def test_stopping_the_scratchpad_stops_a_program_a_finished_command_left(tmp_path: Path):
    pid_file = tmp_path / "left.pid"
    (cell,) = await _run(tmp_path, command_cell(command=f"sleep 300 & echo $! > {pid_file}", cwd=None, timeout_s=20))
    assert "[exit code: 0]" in cell.stdout
    await _gone(int(pid_file.read_text()))


@pytest.mark.slow
@pytest.mark.skipif(sys.platform != "darwin", reason="Seatbelt is macOS only")
async def test_the_mac_sandbox_does_not_keep_a_commands_programs_alive(tmp_path: Path):
    from anton.core.backends.seatbelt import SeatbeltSandbox

    project = tmp_path / "home" / "project"
    project.mkdir(parents=True)
    pad = LocalScratchpadRuntime(
        "main", coding_provider="anthropic", coding_model="", coding_api_key="", coding_base_url="",
        workspace_path=project, seatbelt_sandbox=SeatbeltSandbox(
            project_dir=project, private_dir=tmp_path / "private", denied_roots=(tmp_path / "home",)),
    )
    await pad.start()
    try:
        timed_out = await pad.execute(
            command_cell(command=f"sleep 300 & echo $! > {project}/a.pid; wait", cwd=None, timeout_s=2))
        assert "[timed out after 2 s and was stopped]" in timed_out.stdout, timed_out
        await _gone(int((project / "a.pid").read_text()))
        await pad.execute(command_cell(command=f"sleep 300 & echo $! > {project}/b.pid", cwd=None, timeout_s=20))
    finally:
        await pad.close()
    await _gone(int((project / "b.pid").read_text()))


@pytest.mark.slow
@posix_only
async def test_a_command_leaves_no_process_of_its_own_behind(tmp_path: Path):
    count = (
        "import os, subprocess\n"
        "rows = subprocess.run(['ps', '-A', '-o', 'ppid='], capture_output=True, text=True).stdout.split()\n"
        "print(rows.count(str(os.getpid())))"
    )
    _, after_true, _, _, after_all = await _run(
        tmp_path,
        command_cell(command="true", cwd=None, timeout_s=20), count,
        command_cell(command="sleep 1 >/dev/null 2>&1 &", cwd=None, timeout_s=20),
        command_cell(command="sleep 300 & wait", cwd=None, timeout_s=1),
        "import time\ntime.sleep(3)\n" + count,
    )
    assert after_true.stdout == after_all.stdout == "1\n"  # the ps itself


@posix_only
def test_output_that_ends_inside_a_character_shows_that_it_was_cut(capsys):
    exec(compile(command_cell(command="printf 'caf\\303'", cwd=None, timeout_s=20), "cell", "exec"), {})
    assert capsys.readouterr().out == "caf\ufffd\n[exit code: 0]\n"


@posix_only
def test_a_flood_of_output_is_held_only_at_both_ends(monkeypatch):
    import io

    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    try:
        exec(compile(command_cell(command="head -c 3000000 /dev/zero | tr '\\0' x; echo; echo the-end",
                                  cwd=None, timeout_s=30), "cell", "exec"), {})
    finally:
        monkeypatch.undo()
    printed = out.getvalue()
    assert len(printed) < 60_000
    assert printed.startswith("x" * 1000) and "characters not shown ...]" in printed
    assert printed.endswith("the-end\n\n[exit code: 0]\n")


class _FakeAsyncIter:
    def __init__(self, items):
        self._items = list(items)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._items:
            raise StopAsyncIteration
        return self._items.pop(0)


async def test_a_turn_runs_the_command_then_the_agents_cell_in_another_scratchpad(tmp_path: Path):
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

        async def execute_streaming(self, code, **kwargs):
            ran.append(code)
            yield Cell(code=code, stdout="42\n", stderr="", error=None)

    def reply(text: str, tool: str = "", tool_input: dict | None = None) -> LLMResponse:
        return LLMResponse(
            content=text,
            tool_calls=[ToolCall(id=f"tc_{tool}", name=tool, input=tool_input)] if tool else [],
            usage=Usage(input_tokens=10, output_tokens=20),
            stop_reason="tool_use" if tool else "end_turn",
        )

    workspace = MagicMock(base=tmp_path)
    workspace.artifacts_dir = tmp_path / "artifacts"
    llm = make_mock_llm()
    llm.generate_object_code = AsyncMock(return_value=_VerifierVerdict(status="COMPLETE", reason="done"))
    own_cell = {"action": "exec", "name": "analysis", "code": "print(42)", "one_line_description": "Compute"}
    replies = [
        reply("Checking.", "run_command", {"command": "git status"}),
        reply("Computing.", "scratchpad", own_cell),
        reply("Done."),
    ]
    llm.plan_stream = lambda **kw: _FakeAsyncIter([StreamComplete(response=replies.pop(0))])
    session = ChatSession(ChatSessionConfig(llm_client=llm, workspace=workspace))
    session._scratchpads.get_or_create = AsyncMock(return_value=_Pad())
    try:
        async for _ in session.turn_stream("what changed?"):
            pass
    finally:
        await session.close()

    assert len(ran) == 2 and repr("git status") in ran[0] and ran[1] == "print(42)"
    results = [
        block["content"]
        for message in session.history if message["role"] == "user" and isinstance(message["content"], list)
        for block in message["content"] if block.get("type") == "tool_result"
    ]
    assert len(results) == 2 and "42" in str(results[1])
    assert all(part in str(results[0]) for part in ("On branch main", "[exit code: 0]", f"[scratchpad: {DEFAULT_PAD}]"))


@pytest.mark.parametrize("cwd", [None, "/tmp/x y"])
@pytest.mark.parametrize("command", ["git status", "echo 'a' \"b\" $C", "cat <<'E'\nproc.wait(timeout=1)\nE", "echo é\\n"])
def test_a_command_reads_back_from_its_cell(command: str, cwd: str | None):
    assert command_of(command_cell(command=command, cwd=cwd, timeout_s=7)) == command


def test_a_cell_changed_from_the_one_the_tool_makes_has_no_command():
    """The approval card shows a command only for a cell that runs it and nothing else."""
    cell = command_cell(command="git status", cwd=None, timeout_s=7)
    assert command_of(cell + "\nimport os\nos.remove('a')") is None
    assert command_of(cell.replace("stdin=subprocess.DEVNULL", "stdin=open('a')")) is None
    assert command_of("print('git status')") is None and command_of("def _anton_run_command():\n  (") is None
