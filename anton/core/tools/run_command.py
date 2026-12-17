"""The `run_command` tool: one shell command, run as a scratchpad cell, so it
gets the cell sandbox, the write check, the timeouts and the output caps."""

from __future__ import annotations

from typing import TYPE_CHECKING

from anton.core.settings import CoreSettings
from anton.core.tools.registry import ToolOutcome
from anton.core.tools.tool_defs import ToolDef

if TYPE_CHECKING:
    from anton.core.session import ChatSession

DEFAULT_TIMEOUT_S = 60
MAX_TIMEOUT_S = 1800
#: The pad a command runs in when the conversation has none yet.
DEFAULT_PAD = "main"
#: How much of a command's output the cell holds from each end, above what a cell result shows.
_KEEP_CHARS = 20_000

# The command and cwd go in as literals, so the write check reads the real
# command. Output is copied as it arrives, so a stopped command shows its part.
_CELL = '''\
def _anton_run_command():
    import codecs, os, signal, subprocess, sys, threading

    out = sys.stdout
    try:
        proc = subprocess.Popen({command!r}, shell=True, cwd={cwd!r}, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except OSError as exc:
        out.write("[could not start: " + str(exc) + "]\\n")
        return
    keep = {keep!r}
    tail = [""]
    dropped = [0]

    def copy():
        decode = codecs.getincrementaldecoder("utf-8")("replace").decode
        shown = 0
        while True:
            data = proc.stdout.read1(65536)
            if not data:
                return
            text = decode(data)
            head = text[: keep - shown]
            out.write(head)
            shown += len(head)
            rest = tail[0] + text[len(head):]
            dropped[0] += max(0, len(rest) - keep)
            tail[0] = rest[-keep:]

    def started_by(root):
        # The command stays in the pad's process group, which stopping the pad
        # kills, so a timeout finds its programs by parent instead.
        pairs = []
        try:
            if os.path.isdir("/proc/self"):
                for name in os.listdir("/proc"):
                    if name.isdigit():
                        try:
                            with open("/proc/" + name + "/stat") as stat:
                                pairs.append((int(name), int(stat.read().rsplit(")", 1)[1].split()[1])))
                        except (OSError, ValueError, IndexError):
                            pass
            else:
                listed = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True).stdout
                for row in listed.splitlines():
                    if len(row.split()) == 2 and row.replace(" ", "").isdigit():
                        pairs.append((int(row.split()[0]), int(row.split()[1])))
        except OSError:
            pass
        found, todo = [], [root]
        while todo:
            pid = todo.pop()
            found.append(pid)
            todo += [child for child, parent in pairs if parent == pid and child not in found]
        return found

    reader = threading.Thread(target=copy, daemon=True)
    reader.start()
    try:
        note = "exit code: " + str(proc.wait(timeout={timeout!r}))
    except subprocess.TimeoutExpired:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        else:
            for pid in started_by(proc.pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
        proc.wait()
        note = "timed out after {timeout!r} s and was stopped"
    reader.join(2)
    if dropped[0]:
        out.write("\\n[... " + str(dropped[0]) + " characters not shown ...]\\n")
    out.write(tail[0] + "\\n[" + note + "]\\n")

try:
    _anton_run_command()
finally:
    del _anton_run_command
'''


def command_cell(*, command: str, cwd: str | None, timeout_s: int) -> str:
    """The cell that runs `command` and prints its output and exit code."""
    return _CELL.format(command=command, cwd=cwd, timeout=timeout_s, keep=_KEEP_CHARS)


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
    if not known:
        return DEFAULT_PAD
    pads = getattr(manager, "pads", None)
    live = [name for name in pads if name in known] if isinstance(pads, dict) else []
    # The one started last in this turn, else any the conversation used.
    return live[-1] if live else min(known)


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
    cell_cap = CoreSettings().cell_total_max
    if cell_cap > 0:
        # A cell gets its estimate plus 30 s at least, up to this cap.
        timeout_s = max(1, min(timeout_s, cell_cap - 30))

    from anton.core.tools.tool_handlers import handle_scratchpad

    return await handle_scratchpad(session, {
        "action": "exec",
        "name": _pad_name(session),
        "code": command_cell(command=command, cwd=cwd or None, timeout_s=timeout_s),
        "one_line_description": "Run: " + " ".join(command.split())[:80],
        # The cell's own budget comes from this, and is above the command's.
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
