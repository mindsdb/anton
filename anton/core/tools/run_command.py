"""The `run_command` tool: one shell command, run as a scratchpad cell, so it
gets the cell sandbox, the write check, the timeouts and the output caps."""

from __future__ import annotations

import ast
import re
from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple

from anton.core.settings import CoreSettings
from anton.core.tools.registry import ToolOutcome
from anton.core.tools.tool_defs import ToolDef
from anton.core.utils.scratchpad import CELL_NOT_RUN_REASONS

if TYPE_CHECKING:
    from anton.core.session import ChatSession

DEFAULT_TIMEOUT_S = 60
MAX_TIMEOUT_S = 1800
#: The pad a command runs in when the conversation has none yet.
DEFAULT_PAD = "main"
#: How much of a command's output the cell holds from each end, above what a cell result shows.
_KEEP_CHARS = 20_000

# Reads the command's group, then waits: a second line dismisses it, a closed pipe means the pad is gone.
_WATCH = 'read group && { read done || kill -s KILL -- "-$group"; }'

# The command and cwd go in as literals, so the write check reads the real
# command. Output is copied as it arrives, so a stopped command shows its part.
_CELL = '''\
def _anton_run_command():
    import codecs, contextlib, os, signal, subprocess, sys, threading, time

    out = sys.stdout
    posix = sys.platform != "win32"
    if posix:
        # The command gets its own process group, so a timeout can stop all of it.
        # Stopping the pad doesn't reach that group: this shell does, when the pad's end of its pipe closes.
        gone, alive = os.pipe()
        watcher = subprocess.Popen(["/bin/sh", "-c", {watch!r}], stdin=gone, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, start_new_session=True)
        os.close(gone)

    def dismiss(line=b""):
        if posix:
            with contextlib.suppress(OSError):
                os.write(alive, line)
            os.close(alive)
            watcher.wait()

    def dismiss_when_empty():
        while True:
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                return dismiss(b"done\\n")
            except OSError:
                pass
            time.sleep(0.5)

    try:
        proc = subprocess.Popen({command!r}, shell=True, cwd={cwd!r}, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=posix)
    except BaseException as exc:
        dismiss()
        if not isinstance(exc, OSError):
            raise
        out.write("[could not start: " + str(exc) + "]\\n")
        return
    if posix:
        # The new session's group id is its pid. Written here, not by a preexec_fn, which can deadlock in a pad with threads.
        with contextlib.suppress(OSError):
            os.write(alive, (str(proc.pid) + "\\n").encode())
    keep = {keep!r}
    tail = [""]
    dropped = [0]

    def copy():
        decode = codecs.getincrementaldecoder("utf-8")("replace").decode
        shown = 0
        while True:
            data = proc.stdout.read1(65536)
            text = decode(data, not data)
            head = text[: keep - shown]
            out.write(head)
            shown += len(head)
            rest = tail[0] + text[len(head):]
            dropped[0] += max(0, len(rest) - keep)
            tail[0] = rest[-keep:]
            if not data:
                return

    def started_by(root):
        # Finds a program that made its own process group, as `timeout` does.
        # The Mac sandbox refuses ps, so there only the command's own group is stopped.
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
        if posix:
            started = started_by(proc.pid)
            with contextlib.suppress(OSError):
                os.killpg(proc.pid, signal.SIGKILL)
            for pid in started:
                with contextlib.suppress(OSError):
                    os.kill(pid, signal.SIGKILL)
        else:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        proc.wait()
        note = "timed out after {timeout!r} s and was stopped"
    reader.join(2)
    if posix:
        # A program it left running keeps the watcher until it ends.
        tidy = threading.Thread(target=dismiss_when_empty, daemon=True)
        tidy.start()
        tidy.join(0.1)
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
    return _CELL.format(command=command, cwd=cwd, timeout=timeout_s, keep=_KEEP_CHARS, watch=_WATCH)


def command_of(code: str) -> str | None:
    """The command of a cell `command_cell` made; None for any other cell."""
    return None if (made := _made_from(code)) is None else made.command


def folder_of(code: str) -> str | None:
    """The folder such a cell runs its command in; None where it names none."""
    return None if (made := _made_from(code)) is None else made.cwd


class _MadeFrom(NamedTuple):
    command: str
    cwd: str | None


def _made_from(code: str) -> _MadeFrom | None:
    """What `command_cell` was given for this cell; None for any other cell.

    The cell is made again from what it says and must come out the same, so
    code that only looks like such a cell isn't shown as its command."""
    if not code.startswith("def _anton_run_command():"):
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for call in ast.walk(tree):
        if isinstance(call, ast.Call) and ast.unparse(call.func) == "subprocess.Popen" and call.args:
            given = {k.arg: k.value for k in call.keywords}
            if isinstance(call.args[0], ast.Constant) and isinstance(cwd := given.get("cwd"), ast.Constant):
                command = call.args[0].value
                # The command's own text may hold the same words.
                waits = {int(seconds) for seconds in re.findall(r"proc\.wait\(timeout=(\d+)\)", code)}
                if any(code == command_cell(command=command, cwd=cwd.value, timeout_s=wait) for wait in waits):
                    return _MadeFrom(command, cwd.value)
    return None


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


def _with_pad_name(outcome: ToolOutcome, pad: str) -> ToolOutcome:
    """Name the scratchpad in the result, so the agent can read `last_output` there when the output was cut."""
    if outcome.reason in CELL_NOT_RUN_REASONS:
        return outcome
    note = f"[scratchpad: {pad}]"
    if isinstance(outcome.content, str):
        return replace(outcome, content=f"{outcome.content.rstrip()}\n{note}")
    return replace(outcome, content=[*outcome.content, {"type": "text", "text": note}])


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

    pad = _pad_name(session)
    outcome = await handle_scratchpad(session, {
        "action": "exec",
        "name": pad,
        "code": command_cell(command=command, cwd=cwd or None, timeout_s=timeout_s),
        "one_line_description": "Run: " + " ".join(command.split())[:80],
        # The cell's own budget comes from this, and is above the command's.
        "estimated_execution_time_seconds": timeout_s,
    }, agent_cell=False)
    return _with_pad_name(outcome, pad)


RUN_COMMAND_TOOL = ToolDef(
    name="run_command",
    description=(
        "Run one shell command line and get its output (stdout and stderr together, 10,000-char cap) "
        "and exit code. Runs in your scratchpad's sandbox, working folder and environment. If you "
        f"have none, it opens `{DEFAULT_PAD}`: use that one for Python too. The result names the scratchpad; "
        "`last_output` of a cut result is there. A command that changes or deletes files may need the user's approval first. Not interactive: "
        "stdin is empty."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The command line, as typed in a shell."},
            "cwd": {"type": "string", "description": "Folder to run in. Defaults to the scratchpad's working folder."},
            "timeout_s": {
                "type": "integer",
                "description": f"Stop the command after this many seconds. Default {DEFAULT_TIMEOUT_S}, "
                               f"at most {MAX_TIMEOUT_S}. A program it detached into its own session keeps running.",
            },
        },
        "required": ["command"],
    },
    handler=handle_run_command,
)
