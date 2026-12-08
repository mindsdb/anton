"""Strictly gated headless SWE mini-bash tool and prompt (`ANTON_SWE_MODE=1`).

Replaces Anton's Cowork prompt, scratchpad, and artifact tooling ONLY when
`ANTON_SWE_MODE` is explicitly enabled in the environment. Default Anton /
Cowork / Core Four sessions never import or activate this mode.
"""

from __future__ import annotations

import asyncio
from collections import deque
import contextlib
from dataclasses import dataclass
import errno
import os
from pathlib import Path
import select
import shlex
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from typing import TYPE_CHECKING

from anton.core.tools.registry import ToolOutcome
from anton.core.tools.tool_defs import ToolDef

if TYPE_CHECKING:
    from anton.core.session import ChatSession

SWE_MODE_ENV = "ANTON_SWE_MODE"
SWE_TOOL_ALLOWLIST = frozenset({"bash", "read_image"})

DEFAULT_TIMEOUT_S = 180
MIN_TIMEOUT_S = 1
MAX_TIMEOUT_S = 600

HEAD_CHARS = 6_000
TAIL_CHARS = 10_000
MAX_OUTPUT_CHARS = HEAD_CHARS + TAIL_CHARS

# Streaming byte bounds so runaway output (e.g. `yes`) stays O(1) in RAM.
# Up to _EXACT_BUFFER_BYTES we decode exact UTF-8 and do exact character slicing;
# beyond that we retain the first _HEAD_BYTES and rolling last _TAIL_BYTES.
_EXACT_BUFFER_BYTES = 131_072
_HEAD_BYTES = HEAD_CHARS * 4
_TAIL_BYTES = TAIL_CHARS * 4

# Grace period after the main bash process exits to drain any buffered pipe bytes
# without hanging forever if a background child kept stdout/stderr open.
_POST_EXIT_DRAIN_S = 0.4
_TERM_GRACE_S = 2.0


def swe_mode_enabled() -> bool:
    """Return True iff headless SWE mini-bash mode is explicitly enabled."""
    raw = (os.environ.get(SWE_MODE_ENV) or "").strip().lower()
    return raw in ("1", "true", "yes", "on")


@dataclass
class SweBashState:
    """Persistent working directory state shared across `bash` calls in one session."""

    initial_cwd: Path
    cwd: Path

    @classmethod
    def create(cls, initial_cwd: Path | str | None = None) -> "SweBashState":
        base = Path(initial_cwd).resolve() if initial_cwd else Path.cwd().resolve()
        return cls(initial_cwd=base, cwd=base)

    def current_cwd(self) -> Path:
        if self.cwd.is_dir():
            return self.cwd
        if self.initial_cwd.is_dir():
            self.cwd = self.initial_cwd
            return self.cwd
        return Path("/")


class _BoundedOutputCollector:
    """O(1)-memory head+tail byte collector for subprocess stdout+stderr."""

    def __init__(self) -> None:
        self._exact: bytearray | None = bytearray()
        self._head: bytes = b""
        self._tail: deque[bytes] = deque()
        self._tail_len: int = 0
        self.total_bytes: int = 0

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        self.total_bytes += len(chunk)
        if self._exact is not None:
            self._exact.extend(chunk)
            if len(self._exact) > _EXACT_BUFFER_BYTES:
                self._head = bytes(self._exact[:_HEAD_BYTES])
                tail_slice = bytes(self._exact[-_TAIL_BYTES:])
                self._tail = deque([tail_slice]) if tail_slice else deque()
                self._tail_len = len(tail_slice)
                self._exact = None
            return

        if len(chunk) >= _TAIL_BYTES:
            self._tail.clear()
            trimmed = chunk[-_TAIL_BYTES:]
            self._tail.append(trimmed)
            self._tail_len = len(trimmed)
            return

        self._tail.append(chunk)
        self._tail_len += len(chunk)
        while self._tail_len > _TAIL_BYTES and len(self._tail) > 1:
            excess = self._tail_len - _TAIL_BYTES
            oldest = self._tail[0]
            if len(oldest) <= excess:
                self._tail.popleft()
                self._tail_len -= len(oldest)
            else:
                self._tail[0] = oldest[excess:]
                self._tail_len -= excess
                break

    def render(self) -> str:
        if self._exact is not None:
            text = self._exact.decode("utf-8", errors="replace").replace("\x00", "")
            return truncate_head_tail(text)

        head_text = self._head.decode("utf-8", errors="replace").replace("\x00", "")
        tail_raw = b"".join(self._tail)
        tail_text = tail_raw.decode("utf-8", errors="replace").replace("\x00", "")
        head_part = head_text[:HEAD_CHARS]
        tail_part = tail_text[-TAIL_CHARS:] if TAIL_CHARS > 0 else ""
        kept_bytes = len(head_part.encode("utf-8")) + len(tail_part.encode("utf-8"))
        omitted_bytes = max(self.total_bytes - kept_bytes, 0)
        return (
            f"{head_part}\n"
            f"... [truncated ~{omitted_bytes:,} bytes of output] ...\n"
            f"{tail_part}"
        )


def truncate_head_tail(
    text: str, *, head_chars: int = HEAD_CHARS, tail_chars: int = TAIL_CHARS
) -> str:
    """Keep the first `head_chars` and last `tail_chars` characters of `text`."""
    limit = head_chars + tail_chars
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    head = text[:head_chars]
    tail = text[-tail_chars:] if tail_chars > 0 else ""
    return f"{head}\n... [truncated {omitted:,} chars] ...\n{tail}"


def _bash_executable() -> str:
    found = shutil.which("bash")
    if found:
        return found
    if os.path.exists("/bin/bash"):
        return "/bin/bash"
    return "/bin/sh"


def _bash_env() -> dict[str, str]:
    """Container environment with real PATH preserved and internal ANTON_* vars removed."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTON_")}
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("DEBIAN_FRONTEND", "noninteractive")
    env["PAGER"] = "cat"
    env["GIT_PAGER"] = "cat"
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _wrap_command_with_cwd_trap(command: str, cwd_file: Path) -> str:
    """Capture final $PWD via EXIT trap without altering exit status or heredocs."""
    quoted = shlex.quote(str(cwd_file))
    return f"trap '{{ set +x; }} 2>/dev/null; pwd > {quoted} 2>/dev/null' EXIT\n{command}\n"


def _kill_process_group_sync(proc: subprocess.Popen) -> None:
    """Terminate and reap the subprocess and every descendant in its process group."""
    pid = proc.pid
    if proc.poll() is None:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pid, signal.SIGTERM)
        try:
            proc.wait(timeout=_TERM_GRACE_S)
        except subprocess.TimeoutExpired:
            pass
    # Ensure any surviving children/grandchildren in the process group are killed too.
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pid, signal.SIGKILL)
    if proc.poll() is None:
        with contextlib.suppress(Exception):
            proc.wait(timeout=5.0)


def _clamp_timeout(raw: object) -> int:
    if raw is None or isinstance(raw, bool):
        return DEFAULT_TIMEOUT_S
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT_S
    return max(MIN_TIMEOUT_S, min(MAX_TIMEOUT_S, val))


def _run_bash_blocking(
    *,
    shell: str,
    wrapped: str,
    cwd: Path,
    timeout_s: int,
    cancel_event: threading.Event,
) -> tuple[int, str, bool, bool]:
    """Run bash in its own session/process group, returning (rc, output, timed_out, bg_open)."""
    proc = subprocess.Popen(
        [shell, "-c", wrapped],
        cwd=str(cwd),
        env=_bash_env(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    collector = _BoundedOutputCollector()
    eof_reached = False
    timed_out = False
    bg_open = False
    deadline = time.monotonic() + timeout_s
    exited_at: float | None = None

    try:
        while True:
            if cancel_event.is_set():
                _kill_process_group_sync(proc)
                break

            now = time.monotonic()
            rc = proc.poll()
            if rc is None and now >= deadline:
                timed_out = True
                _kill_process_group_sync(proc)
                exited_at = time.monotonic()
            elif rc is not None and exited_at is None:
                exited_at = now

            if exited_at is None:
                wait_slice = min(0.1, max(0.01, deadline - now))
            else:
                remaining_drain = _POST_EXIT_DRAIN_S - (now - exited_at)
                if remaining_drain <= 0:
                    bg_open = not timed_out and not eof_reached
                    break
                wait_slice = min(0.05, remaining_drain)

            try:
                ready, _, _ = select.select([fd], [], [], wait_slice)
            except (OSError, ValueError):
                break

            if ready:
                try:
                    chunk = os.read(fd, 8192)
                except OSError as exc:
                    if exc.errno in (errno.EIO, errno.EBADF):
                        eof_reached = True
                        break
                    raise
                if not chunk:
                    eof_reached = True
                    if proc.poll() is not None:
                        break
                else:
                    collector.feed(chunk)
            elif exited_at is not None and eof_reached:
                break
    finally:
        with contextlib.suppress(Exception):
            proc.stdout.close()
        if proc.poll() is None:
            _kill_process_group_sync(proc)

    rc = proc.returncode if proc.returncode is not None else -1
    return rc, collector.render(), timed_out, bg_open


async def handle_swe_bash(session: "ChatSession", tc_input: dict) -> ToolOutcome:
    """Execute a bash command with persistent cwd, process-group timeout cleanup, and head+tail truncation."""
    command = tc_input.get("command") if isinstance(tc_input, dict) else None
    if not isinstance(command, str) or not command.strip():
        return ToolOutcome(
            content="Error: `command` must be a non-empty string.",
            ok=False,
            reason="missing_command",
        )

    timeout_s = _clamp_timeout(tc_input.get("timeout_s"))

    state: SweBashState | None = getattr(session, "_swe_bash_state", None)
    if state is None:
        base = getattr(getattr(session, "_workspace", None), "base", None)
        state = SweBashState.create(base)
        with contextlib.suppress(AttributeError):
            session._swe_bash_state = state

    prev_cwd = state.current_cwd()
    shell = _bash_executable()

    fd, cwd_tmp = tempfile.mkstemp(prefix="anton-swe-cwd-", suffix=".txt")
    os.close(fd)
    cwd_file = Path(cwd_tmp)

    wrapped = _wrap_command_with_cwd_trap(command, cwd_file)
    cancel_event = threading.Event()

    timed_out = False
    try:
        rc, output, timed_out, bg_open = await asyncio.to_thread(
            _run_bash_blocking,
            shell=shell,
            wrapped=wrapped,
            cwd=prev_cwd,
            timeout_s=timeout_s,
            cancel_event=cancel_event,
        )
    except asyncio.CancelledError:
        cancel_event.set()
        raise
    except OSError as exc:
        return ToolOutcome(
            content=f"Error: failed to start bash: {exc}",
            ok=False,
            reason="spawn_failed",
        )
    finally:
        new_cwd_str = ""
        if not timed_out:
            with contextlib.suppress(OSError):
                new_cwd_str = cwd_file.read_text(encoding="utf-8", errors="replace").strip()
        with contextlib.suppress(OSError):
            cwd_file.unlink(missing_ok=True)

    cwd_changed = False
    if new_cwd_str:
        candidate = Path(new_cwd_str)
        if candidate.is_dir():
            resolved = candidate.resolve()
            if resolved != prev_cwd:
                state.cwd = resolved
                cwd_changed = True

    if not output:
        output = "(no output)"

    if timed_out:
        header = f"exit_code: -1 (timed out after {timeout_s}s; process group terminated)"
        return ToolOutcome(content=f"{header}\n{output}", ok=False, reason="timeout")

    header = f"exit_code: {rc}"
    if cwd_changed:
        header += f" | cwd: {state.cwd}"
    if bg_open:
        output += (
            "\n[note: a background process kept stdout/stderr open; redirect stdio "
            "(e.g. >/tmp/out.log 2>&1 </dev/null &) when launching daemons]"
        )

    # Normal execution (including non-zero exit codes from pytest, grep, compilers,
    # etc.) is a successful tool call — do not trip Cowork's tool error-streak breaker.
    return ToolOutcome(content=f"{header}\n{output}", ok=True)


SWE_BASH_TOOL = ToolDef(
    name="bash",
    description=(
        "Execute a non-interactive bash command in the container environment with the real PATH. "
        "The working directory persists across calls (`cd` updates it); shell variables and exports "
        "do not persist between separate calls. Returns exit code, cwd (when changed), and combined "
        "stdout/stderr (head+tail truncated if very long)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "Bash command to execute via /bin/bash -c.",
            },
            "timeout_s": {
                "type": "integer",
                "description": f"Timeout in seconds (default {DEFAULT_TIMEOUT_S}, max {MAX_TIMEOUT_S}).",
            },
        },
        "required": ["command"],
    },
    handler=handle_swe_bash,
)


SWE_BASH_TIMEOUT_NUDGE = (
    "\n\n[Note: Multiple bash calls timed out. Check for hung processes, interactive prompts, "
    "or excessive runtime; split long steps or pass a larger timeout_s (up to 600).]"
)


def build_swe_system_prompt(working_dir: Path | str) -> str:
    """Concise ~600-token system prompt for headless SWE mini-bash mode."""
    return (
        "You are an autonomous software engineering agent working directly in a Linux container.\n"
        f"Initial working directory: {working_dir}\n\n"
        "TOOLS\n"
        "- `bash`: Run non-interactive shell commands via `/bin/bash` in the container's real "
        "environment and PATH. The working directory (`cwd`) persists across calls, while shell "
        "variables and exports do not persist between separate calls. Output combines stdout and "
        "stderr with head+tail truncation on very long output. Pass a larger `timeout_s` (up to "
        "600s) for slow builds, compilations, or long tests.\n"
        "- `read_image`: Inspect PNG/JPG/GIF/WEBP/BMP image files directly (e.g., screenshots, "
        "diagrams, plots, or rendered PDF pages).\n\n"
        "WORKFLOW\n"
        "1. Understand the full task first: read every requirement carefully, then batch your "
        "initial workspace inspection (directory layout, existing files, tests, configs, installed "
        "toolchains) into one or two comprehensive `bash` calls rather than many tiny single-line "
        "probes.\n"
        "2. Plan cleanly before editing: identify all affected files, edge cases, exact paths, "
        "CLI signatures, output formats, schemas, permissions, and runtime or memory constraints.\n"
        "3. Make clean, reliable edits: use non-interactive commands only (no `vim`, `less`, or "
        "interactive prompts). For multi-line writes or targeted edits, use quoted heredocs "
        "(`cat <<'EOF' > path`) or small Python scripts rather than fragile nested shell quoting. "
        "For background servers or daemons, redirect stdio (`cmd >/tmp/srv.log 2>&1 </dev/null &`), "
        "verify readiness, and stop temporary test servers before finishing unless the task "
        "explicitly requires a running service.\n"
        "4. Diagnose failures before retrying: read full error messages and tracebacks carefully; "
        "never repeat the exact same failing command unchanged. For computationally heavy or "
        "algorithmic tasks, validate on small cases first and benchmark realistic input sizes so "
        "nothing hangs or times out.\n"
        "5. Verify thoroughly before concluding: test EVERY explicit and implicit requirement "
        "end-to-end in a fresh invocation — exact file paths, filenames, exit codes, stdout/stderr "
        "format, numeric precision, permissions/`PATH`, git state (if requested), and boundary "
        "edge cases. Remove temporary scratch files you created in the workspace so no clutter "
        "remains.\n\n"
        "RESPONSE\n"
        "When all requirements are implemented and verified, stop calling tools and give a "
        "concise summary of the changes made and the verification checks you ran."
    )
