"""The `run_command` tool: one shell command, run as a scratchpad cell, so it
gets the cell sandbox, the write check, the timeouts and the output caps."""

from __future__ import annotations

from typing import TYPE_CHECKING

from anton.core.tools.registry import ToolOutcome
from anton.core.tools.tool_defs import ToolDef

if TYPE_CHECKING:
    from anton.core.session import ChatSession

DEFAULT_TIMEOUT_S = 60
MAX_TIMEOUT_S = 1800
#: The pad a command runs in when the conversation has none yet.
DEFAULT_PAD = "main"

# The command and cwd go in as literals, so the write check reads the real
# command. Output is copied as it arrives, so a stopped command shows its part.
_CELL = '''\
import os as _os, signal as _signal, subprocess as _subprocess, sys as _sys, threading as _threading

def _anton_run_command():
    out = _sys.stdout
    own_group = ({{"creationflags": _subprocess.CREATE_NEW_PROCESS_GROUP}} if _sys.platform == "win32"
                 else {{"start_new_session": True}})
    proc = _subprocess.Popen({command!r}, shell=True, cwd={cwd!r}, stdin=_subprocess.DEVNULL,
                             stdout=_subprocess.PIPE, stderr=_subprocess.STDOUT, text=True, errors="replace",
                             **own_group)

    def copy():
        for line in proc.stdout:
            out.write(line)

    reader = _threading.Thread(target=copy, daemon=True)
    reader.start()
    try:
        note = "exit code: " + str(proc.wait(timeout={timeout!r}))
    except _subprocess.TimeoutExpired:
        if _sys.platform == "win32":
            _subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        else:
            try:
                _os.killpg(proc.pid, _signal.SIGKILL)
            except ProcessLookupError:
                pass
        proc.wait()
        note = "timed out after {timeout!r} s and was stopped"
    reader.join(2)
    out.write("\\n[" + note + "]\\n")

_anton_run_command()
del _anton_run_command
'''


def command_cell(*, command: str, cwd: str | None, timeout_s: int) -> str:
    """The cell that runs `command` and prints its output and exit code."""
    return _CELL.format(command=command, cwd=cwd, timeout=timeout_s)


def _timeout(value: object) -> int | None:
    """`timeout_s` as whole seconds within the limits, or None when it is no number."""
    if value is None:
        return DEFAULT_TIMEOUT_S
    if isinstance(value, bool):
        return None
    try:
        seconds = int(float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    return max(1, min(seconds, MAX_TIMEOUT_S))


def _pad_name(session: ChatSession) -> str:
    """A scratchpad the agent already works in, so the command shares its folder and environment."""
    known = set(getattr(session, "_agent_scratchpad_names", None) or ())
    manager = getattr(session, "_scratchpads", None)
    if manager is not None and hasattr(manager, "agent_pads"):
        try:
            known |= set(manager.agent_pads())
        except Exception:
            pass
    return min(known) if known else DEFAULT_PAD


async def handle_run_command(session: ChatSession, tc_input: dict) -> str | ToolOutcome:
    command = tc_input.get("command")
    if not isinstance(command, str) or not command.strip():
        return ToolOutcome(
            content="Not run: `command` is required, as one shell command line.",
            ok=False, reason="run_command_bad_input",
        )
    cwd = tc_input.get("cwd")
    if cwd is not None and not isinstance(cwd, str):
        return ToolOutcome(content="Not run: `cwd` must be a folder path.", ok=False, reason="run_command_bad_input")
    timeout_s = _timeout(tc_input.get("timeout_s"))
    if timeout_s is None:
        return ToolOutcome(
            content="Not run: `timeout_s` must be a number of seconds.", ok=False, reason="run_command_bad_input"
        )

    from anton.core.tools.tool_handlers import handle_scratchpad

    return await handle_scratchpad(session, {
        "action": "exec",
        "name": _pad_name(session),
        "code": command_cell(command=command, cwd=cwd or None, timeout_s=timeout_s),
        "one_line_description": "Run: " + " ".join(command.split())[:80],
        # The cell's own budget comes from this, and is always above the command's.
        "estimated_execution_time_seconds": timeout_s,
    })


RUN_COMMAND_TOOL = ToolDef(
    name="run_command",
    description=(
        "Run one shell command line and get its output (stdout and stderr together, 10,000-char cap) "
        "and exit code. Runs in your scratchpad's sandbox, working folder and environment; a command "
        "that changes or deletes files may need the user's approval first. Not interactive: stdin is "
        "empty. Use the scratchpad for Python."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The command line, as typed in a shell."},
            "cwd": {"type": "string", "description": "Folder to run in. Defaults to the scratchpad's working folder."},
            "timeout_s": {
                "type": "integer",
                "description": f"Stop the command after this many seconds. Default {DEFAULT_TIMEOUT_S}, "
                               f"at most {MAX_TIMEOUT_S}.",
            },
        },
        "required": ["command"],
    },
    handler=handle_run_command,
)
