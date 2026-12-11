"""Strictly gated headless SWE mini-bash tool and prompt (`ANTON_SWE_MODE=1`).

Replaces Anton's Cowork prompt, scratchpad, and artifact tooling ONLY when
`ANTON_SWE_MODE` is explicitly enabled in the environment. Default Anton /
Cowork / Core Four sessions never import or activate this mode.
"""

from __future__ import annotations

import asyncio
from collections import deque
import contextlib
from dataclasses import dataclass, field
import difflib
import errno
import json
import logging
import math
import os
from pathlib import Path
import re
import select
import shlex
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from typing import TYPE_CHECKING

from anton.core.llm.provider import swe_mode_enabled, usage_log_enabled
from anton.core.tools.registry import ToolOutcome
from anton.core.tools.tool_defs import ToolDef

if TYPE_CHECKING:
    from anton.core.session import ChatSession

_pacing_usage_logger = logging.getLogger("anton.usage")

SWE_TOOL_ALLOWLIST = frozenset({"bash", "edit_file", "read_image"})
SWE_COMPACTION_MAX_TOKENS = 400_000

AGENT_TIMEOUT_ENV = "ANTON_FH_AGENT_TIMEOUT_SEC"
WALL_CLOCK_WARN_FRACTION = 0.70
WALL_CLOCK_URGENT_FRACTION = 0.88
NOTHING_WRITTEN_FRACTION = 0.33
# Seconds kept back from a command's timeout so the agent can still reply.
_REPLY_RESERVE_S = 30
NONZERO_EXIT_STREAK_TRIGGER = 4
NONZERO_EXIT_STREAK_MAX_NUDGES = 2

_MAX_EDIT_FILE_BYTES = 10 * 1024 * 1024
_MISMATCH_MAX_LINES = 30
_MISMATCH_MAX_CHARS = 2_400
_SUCCESS_MAX_LINES = 20
_SUCCESS_MAX_CHARS = 1_200

DEFAULT_TIMEOUT_S = 180
MIN_TIMEOUT_S = 1
MAX_TIMEOUT_S = 600

HEAD_CHARS = 3_000
TAIL_CHARS = 6_000
MAX_OUTPUT_CHARS = HEAD_CHARS + TAIL_CHARS

# Streaming byte bounds so runaway output (e.g. `yes`) stays O(1) in RAM.
# Up to _EXACT_BUFFER_BYTES we decode exact UTF-8, sanitize ANSI/CR/repeats,
# and do exact character slicing; beyond that we retain the first _HEAD_BYTES
# and rolling last _TAIL_BYTES (sized with headroom for pre-sanitization noise).
_EXACT_BUFFER_BYTES = 262_144
_HEAD_BYTES = 32_768
_TAIL_BYTES = 65_536

_REPEAT_LINE_COLLAPSE_THRESHOLD = 4
_MAX_CONSECUTIVE_BLANK_LINES = 2

# Programs that wait on a terminal or never end; with no TTY they only burn the clock.
_INTERACTIVE_RE = re.compile(
    r"(?:^|[;&|(]|&&|\|\|)\s*(?:sudo\s+)?(?:vim?|nvim|nano|emacs|less|more|top|htop|watch|man"
    r"|tail\b[^\n;&|]*\s-[a-zA-Z]*[fF]\b)(?:\s|$)",
    re.MULTILINE,
)
# A heredoc body is data, not commands; dropped before the check above.
_HEREDOC_BODY_RE = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n.*?^\s*\2\s*$", re.DOTALL | re.MULTILINE)
# Test files the agent edits with edit_file (which only edits existing files).
_TEST_PATH_RE = re.compile(r"(^|/)(tests?|spec)/|(^|/)test_[^/]*$|_test\.[a-z]+$|\.(test|spec)\.[a-z]+$")

# Commands that look like a test run, and commands that look like they change files.
_TEST_COMMAND_RE = re.compile(
    r"\b(pytest|py\.test|unittest|tox|nox|jest|vitest|mocha|bats|ctest|rspec|phpunit"
    r"|go\s+test|cargo\s+test|(npm|yarn|pnpm)\s+(run\s+)?test|make\s+(test|check)"
    r"|mvn\s+test|gradle\w*\s+test|run_tests?)\b"
)
_WRITE_COMMAND_RE = re.compile(
    r"(?<![0-9&>])>{1,2}(?!&)\s*(?!/dev/|/tmp/)[^\s|;&]"
    r"|<<|\btee\b|\bsed\s+(-[a-zA-Z]*i|--in-place)|\bgit\s+(apply|checkout|restore|am)\b"
    r"|\b(mv|cp|rm|patch|touch|ln)\s"
)

_ANSI_ESCAPE_RE = re.compile(
    r"\x1b\[[0-?]*[ -/]*[@-~]"            # CSI sequences (SGR colors, cursor, erase, private modes)
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)" # OSC sequences (window title, hyperlinks)
    r"|\x1b[()#][0-9A-Za-z]"              # Character set designations
    r"|\x1b[=>78cDEHMNOZ\\^_]"            # Common 2-byte VT100/ANSI control escapes
)

# Grace period after the main bash process exits to drain any buffered pipe bytes
# without hanging forever if a background child kept stdout/stderr open.
_POST_EXIT_DRAIN_S = 0.4
_TERM_GRACE_S = 2.0


def agent_timeout_seconds() -> float:
    """Return configured wall-clock agent timeout in seconds, or 0.0 when disabled."""
    raw = (os.environ.get(AGENT_TIMEOUT_ENV) or "").strip()
    if not raw:
        return 0.0
    try:
        val = float(raw)
    except ValueError:
        return 0.0
    if not math.isfinite(val) or val <= 0.0:
        return 0.0
    return val


def _format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 90:
        return f"{sec}s"
    mins, rem = divmod(sec, 60)
    return f"{mins}m" if rem == 0 else f"{mins}m{rem:02d}s"


def _log_pacing_event(kind: str, **fields: object) -> None:
    if usage_log_enabled():
        payload = {"kind": kind, **fields}
        _pacing_usage_logger.info(
            "swe_pacing %s", json.dumps(payload, separators=(",", ":"), default=str)
        )


@dataclass
class SweBashState:
    """Persistent working directory and pacing state for one SWE-mode session."""

    initial_cwd: Path
    cwd: Path
    turn_started_monotonic: float | None = None
    wall_clock_70_emitted: bool = False
    wall_clock_88_emitted: bool = False
    consecutive_nonzero_exits: int = 0
    next_streak_trigger: int = NONZERO_EXIT_STREAK_TRIGGER
    streak_nudge_count: int = 0
    # Facts for the stop check: the last test-like command, writes since it, live background groups.
    last_test_command: str | None = None
    last_test_rc: int | None = None
    writes_since_test: int = 0
    writes_this_turn: int = 0
    nothing_written_emitted: bool = False
    background_groups: dict[int, str] = field(default_factory=dict)
    edited_test_files: list[str] = field(default_factory=list)
    stop_check_done: bool = False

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

    def reset_turn_pacing(self, started_monotonic: float | None = None) -> None:
        self.turn_started_monotonic = (
            time.monotonic() if started_monotonic is None else started_monotonic
        )
        self.wall_clock_70_emitted = False
        self.wall_clock_88_emitted = False
        self.consecutive_nonzero_exits = 0
        self.next_streak_trigger = NONZERO_EXIT_STREAK_TRIGGER
        self.streak_nudge_count = 0
        self.stop_check_done = False
        self.writes_this_turn = 0
        self.nothing_written_emitted = False

    def time_left(self, now: float | None = None) -> float | None:
        """Seconds left in the task's time budget, or None when no budget is set."""
        budget_s = agent_timeout_seconds()
        if budget_s <= 0.0 or self.turn_started_monotonic is None:
            return None
        cur = time.monotonic() if now is None else now
        return max(0.0, budget_s - (cur - self.turn_started_monotonic))

    def record_command(self, command: str, rc: int, *, pgid: int | None = None) -> None:
        """Note a test run, a file change, or a background process left running."""
        if _TEST_COMMAND_RE.search(command):
            self.last_test_command = command
            self.last_test_rc = rc
            self.writes_since_test = 0
        elif _WRITE_COMMAND_RE.search(command):
            self.writes_since_test += 1
            self.writes_this_turn += 1
        if pgid is not None and _group_alive(pgid):
            self.background_groups[pgid] = command

    def record_edit(self, path: Path | str | None = None) -> None:
        self.writes_since_test += 1
        self.writes_this_turn += 1
        if path is not None and _TEST_PATH_RE.search(str(path)) and str(path) not in self.edited_test_files:
            self.edited_test_files.append(str(path))

    def stop_check_note(self, now: float | None = None) -> str | None:
        """Facts that argue against finishing now, once per turn; None when there are none."""
        if self.stop_check_done:
            return None
        facts: list[str] = []
        if self.last_test_command is not None and self.last_test_rc not in (0, None):
            facts.append(
                f"Your last test run exited {self.last_test_rc}: `{_clip(self.last_test_command)}`."
            )
        elif self.last_test_command is not None and self.writes_since_test:
            facts.append(
                f"Files changed after your last test run (`{_clip(self.last_test_command)}`) "
                "and were not tested again."
            )
        if self.edited_test_files:
            shown = ", ".join(f"`{p}`" for p in self.edited_test_files[:3])
            facts.append(
                f"You edited test files ({shown}). If the task supplied them, put them back: "
                "the grader runs its own copy, and weakening a test does not make the code pass."
            )
        live = {g: c for g, c in self.background_groups.items() if _group_alive(g)}
        self.background_groups = live
        for command in list(live.values())[:3]:
            facts.append(
                f"A process started by `{_clip(command)}` is still running; stop it unless the "
                "task needs it running after you finish."
            )
        if not facts:
            return None
        self.stop_check_done = True
        remaining = self.time_left(now)
        left = "" if remaining is None else f" About {_format_duration(remaining)} left."
        return (
            "Before you finish, these facts from this session need a look:\n"
            + "\n".join(f"- {f}" for f in facts)
            + f"\nFix what applies and re-run your checks, or say briefly why it is fine.{left}"
        )

    def record_tool_outcome(self, ok: bool) -> None:
        if ok:
            self.consecutive_nonzero_exits = 0
            self.next_streak_trigger = NONZERO_EXIT_STREAK_TRIGGER
        else:
            self.consecutive_nonzero_exits += 1

    def record_bash_exit(self, rc: int) -> None:
        self.record_tool_outcome(rc == 0)

    def collect_pacing_notes(
        self,
        *,
        turn_rounds: int,
        now: float | None = None,
        started_monotonic: float | None = None,
        skip_streak_nudge: bool = False,
    ) -> list[str]:
        """Return concise KV-cache-preserving pacing/loop-breaker notes for the tool-result footer."""
        cur_now = time.monotonic() if now is None else now
        if self.turn_started_monotonic is None:
            self.turn_started_monotonic = (
                cur_now if started_monotonic is None else started_monotonic
            )

        notes: list[str] = []

        budget_s = agent_timeout_seconds()
        if budget_s > 0.0:
            elapsed = max(0.0, cur_now - self.turn_started_monotonic)
            frac = elapsed / budget_s
            remaining = max(0.0, budget_s - elapsed)
            pct = min(100, int(frac * 100))
            if frac >= WALL_CLOCK_URGENT_FRACTION and not self.wall_clock_88_emitted:
                self.wall_clock_70_emitted = True
                self.wall_clock_88_emitted = True
                notes.append(
                    f"[Time budget: {_format_duration(elapsed)} elapsed ({pct}% of "
                    f"{_format_duration(budget_s)} limit, ~{_format_duration(remaining)} remaining). "
                    "Wrap up now: stop exploration, long stress tests, or sleeps; ensure all "
                    "required files are saved to their final paths, run one fast end-to-end "
                    "check, remove temporary workspace scratch files, and reply with your final "
                    "summary before timeout.]"
                )
                _log_pacing_event(
                    "wall_clock_88",
                    round=turn_rounds,
                    elapsed_s=round(elapsed, 1),
                    budget_s=round(budget_s, 1),
                )
            elif frac >= WALL_CLOCK_WARN_FRACTION and not self.wall_clock_70_emitted:
                self.wall_clock_70_emitted = True
                notes.append(
                    f"[Time budget: {_format_duration(elapsed)} elapsed ({pct}% of "
                    f"{_format_duration(budget_s)} limit, ~{_format_duration(remaining)} remaining). "
                    "Prioritize finishing the core implementation, writing final artifacts to "
                    "their required paths, and running end-to-end verification over further "
                    "exploration or micro-optimization.]"
                )
                _log_pacing_event(
                    "wall_clock_70",
                    round=turn_rounds,
                    elapsed_s=round(elapsed, 1),
                    budget_s=round(budget_s, 1),
                )

            if (
                frac >= NOTHING_WRITTEN_FRACTION
                and not self.writes_this_turn
                and not self.nothing_written_emitted
                and not self.wall_clock_70_emitted
            ):
                self.nothing_written_emitted = True
                notes.append(
                    f"[Time budget: {pct}% used and no file has been written yet. Write a "
                    "working first version of every required output now, then improve it.]"
                )
                _log_pacing_event("nothing_written", round=turn_rounds, elapsed_s=round(elapsed, 1))

        if (
            not skip_streak_nudge
            and not self.wall_clock_88_emitted
            and self.consecutive_nonzero_exits >= self.next_streak_trigger
            and self.streak_nudge_count < NONZERO_EXIT_STREAK_MAX_NUDGES
        ):
            self.streak_nudge_count += 1
            self.next_streak_trigger = self.consecutive_nonzero_exits + NONZERO_EXIT_STREAK_TRIGGER
            notes.append(
                f"[Loop breaker: the last {self.consecutive_nonzero_exits} tool calls failed or exited "
                "non-zero. Stop repeating incremental tweaks: re-read the exact error/traceback "
                "and inspect the actual workspace files and inputs to identify the root cause, "
                "then switch strategy.]"
            )
            _log_pacing_event(
                "nonzero_streak",
                round=turn_rounds,
                streak=self.consecutive_nonzero_exits,
            )

        return notes


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except PermissionError:
        return True  # the group exists, it just isn't ours to signal
    except OSError:
        return False
    return True


def _clip(command: str, limit: int = 120) -> str:
    one_line = " ".join(command.split())
    return one_line if len(one_line) <= limit else one_line[: limit - 3] + "..."


def append_pacing_notes_to_tool_results(tool_results: list[dict], notes: list[str]) -> bool:
    """Add pacing/loop-breaker notes as a text block after the tool results.

    A note inside a tool result is mostly ignored; as its own block it reaches
    Chat Completions models as a separate user message. Appended last, so the cached prefix holds.
    """
    if not tool_results or not notes:
        return False
    if not any(isinstance(e, dict) and e.get("type") == "tool_result" for e in tool_results):
        return False
    tool_results.append({"type": "text", "text": "\n".join(notes)})
    return True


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
            text = self._exact.decode("utf-8", errors="replace")
            return truncate_head_tail(sanitize_bash_output(text))

        head_text = sanitize_bash_output(self._head.decode("utf-8", errors="replace"))
        tail_raw = b"".join(self._tail)
        tail_text = sanitize_bash_output(tail_raw.decode("utf-8", errors="replace"))
        head_part = head_text[:HEAD_CHARS]
        tail_part = tail_text[-TAIL_CHARS:] if TAIL_CHARS > 0 else ""
        kept_bytes = len(head_part.encode("utf-8")) + len(tail_part.encode("utf-8"))
        omitted_bytes = max(self.total_bytes - kept_bytes, 0)
        return (
            f"{head_part}\n"
            f"... [truncated ~{omitted_bytes:,} bytes of output] ...\n"
            f"{tail_part}"
        )


def _collapse_cr_updates(text: str) -> str:
    """Normalize CRLF and collapse bare-CR progress-bar overwrites to final line state."""
    text = text.replace("\r\n", "\n")
    if "\r" not in text:
        return text
    collapsed: list[str] = []
    for line in text.split("\n"):
        if "\r" not in line:
            collapsed.append(line)
            continue
        final = ""
        for part in reversed(line.split("\r")):
            if part.strip():
                final = part
                break
        collapsed.append(final)
    return "\n".join(collapsed)


def _collapse_repeated_lines(text: str) -> str:
    """Collapse streaks of repeated identical lines and long blank-line floods."""
    if "\n" not in text:
        return text
    trailing_nl = text.endswith("\n")
    lines = text[:-1].split("\n") if trailing_nl else text.split("\n")
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if not line.strip():
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            out.extend(lines[i : i + min(j - i, _MAX_CONSECUTIVE_BLANK_LINES)])
            i = j
            continue
        j = i + 1
        while j < n and lines[j] == line:
            j += 1
        run = j - i
        if run >= _REPEAT_LINE_COLLAPSE_THRESHOLD:
            out.append(line)
            out.append(f"... [previous line repeated {run - 1} more times]")
        else:
            out.extend(lines[i:j])
        i = j
    result = "\n".join(out)
    return result + "\n" if trailing_nl else result


def sanitize_bash_output(text: str) -> str:
    """Strip NULs and ANSI escapes, collapse CR progress updates, and deduplicate repeated lines."""
    if not text:
        return ""
    cleaned = text.replace("\x00", "")
    if "\x1b" in cleaned:
        cleaned = _ANSI_ESCAPE_RE.sub("", cleaned)
    cleaned = _collapse_cr_updates(cleaned)
    return _collapse_repeated_lines(cleaned)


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


# Toolchain variables (CARGO_HOME, JAVA_HOME, VIRTUAL_ENV) must pass, so this is a denylist, not the cell allowlist.
_HIDDEN_ENV_PREFIXES = ("ANTON_", "COWORK_", "SCRATCHPAD_CONTROLLER_", "REDIS_", "LANGFUSE_", "POSTHOG_")
_HIDDEN_ENV_NAMES = frozenset({"DATABASE_URI", "DATABASE_URL"})
_SECRET_ENV_NAME_RE = re.compile(r"KEY|TOKEN|SECRET|PASSW|CREDENTIAL|_AUTH", re.IGNORECASE)


def _bash_env() -> dict[str, str]:
    """The container environment minus anton's own settings and anything named like a secret."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().startswith(_HIDDEN_ENV_PREFIXES)
        and k.upper() not in _HIDDEN_ENV_NAMES
        and not _SECRET_ENV_NAME_RE.search(k)
    }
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
) -> tuple[int, str, bool, bool, int]:
    """Run bash in its own session/process group, returning (rc, output, timed_out, bg_open, pgid)."""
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

            if eof_reached:
                # An EOF descriptor stays readable; don't spin on it while the
                # process is still alive (e.g. output redirected away).
                if proc.poll() is not None:
                    break
                time.sleep(wait_slice)
                continue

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
    return rc, collector.render(), timed_out, bg_open, proc.pid


async def handle_swe_bash(session: "ChatSession", tc_input: dict) -> ToolOutcome:
    """Execute a bash command with persistent cwd, process-group timeout cleanup, and head+tail truncation."""
    command = tc_input.get("command") if isinstance(tc_input, dict) else None
    if not isinstance(command, str) or not command.strip():
        return ToolOutcome(
            content="Error: `command` must be a non-empty string.",
            ok=False,
            reason="missing_command",
        )

    if _INTERACTIVE_RE.search(_HEREDOC_BODY_RE.sub("<<", command)):
        return ToolOutcome(
            content=(
                "Error: this command waits on a terminal or never ends (an editor, pager, `top`, "
                "`watch` or `tail -f`). Use `cat`/`sed -n`/`head` to read, `edit_file` or a "
                "heredoc to write, and `tail -n` or a bounded loop to follow a log."
            ),
            ok=False,
            reason="invalid_args",
        )

    timeout_s = _clamp_timeout(tc_input.get("timeout_s"))

    state: SweBashState | None = getattr(session, "_swe_bash_state", None)
    if state is None:
        base = getattr(getattr(session, "_workspace", None), "base", None)
        state = SweBashState.create(base)
        with contextlib.suppress(AttributeError):
            session._swe_bash_state = state

    remaining = state.time_left()
    clipped = remaining is not None and timeout_s > remaining - _REPLY_RESERVE_S
    if clipped:
        timeout_s = max(MIN_TIMEOUT_S, int(remaining - _REPLY_RESERVE_S))

    prev_cwd = state.current_cwd()
    shell = _bash_executable()

    fd, cwd_tmp = tempfile.mkstemp(prefix="anton-swe-cwd-", suffix=".txt")
    os.close(fd)
    cwd_file = Path(cwd_tmp)

    wrapped = _wrap_command_with_cwd_trap(command, cwd_file)
    cancel_event = threading.Event()

    timed_out = False
    try:
        rc, output, timed_out, bg_open, pgid = await asyncio.to_thread(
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
        state.record_bash_exit(-1)
        state.record_command(command, -1)
        why = ", the time left in the task" if clipped else ""
        header = f"exit_code: -1 (timed out after {timeout_s}s{why}; process group terminated)"
        return ToolOutcome(content=f"{header}\n{output}", ok=False, reason="timeout")

    state.record_bash_exit(rc)
    state.record_command(command, rc, pgid=pgid)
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
        "do not persist between separate calls. Batch related commands when practical and keep "
        "stdout concise (output is ANSI/CR-cleaned and head+tail truncated at ~9K chars)."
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

SWE_EDIT_FILE_NUDGE = (
    "\n\n[Note: Multiple edit_file calls failed to match. Inspect the target lines with "
    "`nl -ba <file> | sed -n '<start>,<end>p'` and copy exact whitespace/indentation, "
    "or use a bash heredoc if rewriting most of the file.]"
)


def _format_numbered_lines(
    lines: list[str],
    start_idx: int,
    end_idx: int,
    *,
    max_lines: int,
    max_chars: int,
) -> str:
    """Format 0-based line slice `[start_idx, end_idx)` with 1-based line numbers."""
    start_idx = max(0, start_idx)
    end_idx = min(len(lines), end_idx)
    if start_idx >= end_idx:
        return ""
    clipped_tail = 0
    if end_idx - start_idx > max_lines:
        clipped_tail = (end_idx - start_idx) - max_lines
        end_idx = start_idx + max_lines
    width = len(str(max(end_idx, 1)))
    out: list[str] = []
    used = 0
    for idx in range(start_idx, end_idx):
        line = lines[idx]
        if len(line) > 300:
            line = line[:297] + "..."
        row = f"{idx + 1:>{width}} | {line}"
        if used + len(row) + 1 > max_chars and out:
            clipped_tail += end_idx - idx
            break
        out.append(row)
        used += len(row) + 1
    if clipped_tail > 0:
        out.append(f"... ({clipped_tail} more lines omitted)")
    return "\n".join(out)


def _tab_mismatch_hint(snippet_lines: list[str], old_string: str) -> str:
    snippet_has_tabs = any("\t" in ln for ln in snippet_lines)
    old_has_tabs = "\t" in old_string
    if snippet_has_tabs and not old_has_tabs:
        return " (note: file uses tab indentation here)"
    if old_has_tabs and not snippet_has_tabs:
        return " (note: file uses spaces, not tabs, here)"
    return ""


def _find_closest_context(text: str, old_string: str, display_path: str) -> str:
    """Return crisp line-numbered context near the closest match for a failed edit."""
    file_lines = text.splitlines()
    if not file_lines:
        return f"File {display_path} is empty (0 lines)."

    old_lines = old_string.splitlines()
    norm_file = [ln.strip() for ln in file_lines]
    norm_old = [ln.strip() for ln in old_lines]
    k = len(norm_old)

    # 1. Exact line-by-line match ignoring leading/trailing whitespace (indentation/tabs).
    if k > 0 and any(norm_old):
        ws_matches: list[int] = []
        limit = len(norm_file) - k + 1
        for i in range(max(0, limit)):
            if norm_file[i : i + k] == norm_old:
                ws_matches.append(i)
                if len(ws_matches) >= 5:
                    break
        if ws_matches:
            first = ws_matches[0]
            ctx_start = max(0, first - 2)
            ctx_end = min(len(file_lines), first + k + 2)
            tab_hint = _tab_mismatch_hint(file_lines[first : first + k], old_string)
            extra = (
                f" (also near lines {', '.join(str(m + 1) for m in ws_matches[1:])})"
                if len(ws_matches) > 1
                else ""
            )
            numbered = _format_numbered_lines(
                file_lines,
                ctx_start,
                ctx_end,
                max_lines=_MISMATCH_MAX_LINES,
                max_chars=_MISMATCH_MAX_CHARS,
            )
            return (
                f"Hint: text matches after ignoring leading/trailing whitespace at lines "
                f"{first + 1}-{first + k}{extra}{tab_hint}.\n"
                f"Actual lines in {display_path} ({len(file_lines)} lines total):\n{numbered}"
            )

    # 2. Anchor-guided fuzzy window search (fast even on large files).
    win_len = max(1, min(len(old_lines), len(file_lines)))
    anchors = sorted(
        [(idx, ln) for idx, ln in enumerate(norm_old) if len(ln) >= 3],
        key=lambda pair: -len(pair[1]),
    )[:6]
    cand_starts: set[int] = set()
    for offset, anchor in anchors:
        for j, fln in enumerate(norm_file):
            if anchor in fln or (len(fln) >= 8 and len(anchor) >= 8 and fln in anchor):
                cand_starts.add(max(0, min(j - offset, len(file_lines) - win_len)))
                if len(cand_starts) >= 200:
                    break
        if len(cand_starts) >= 200:
            break

    if not cand_starts and len(file_lines) <= 400:
        cand_starts = set(range(0, max(1, len(file_lines) - win_len + 1)))

    old_norm_joined = "\n".join(norm_old)
    best_ratio = 0.0
    best_start = 0
    best_end = win_len
    if old_norm_joined and cand_starts:
        for s in sorted(cand_starts):
            e = min(len(file_lines), s + win_len)
            win_joined = "\n".join(norm_file[s:e])
            matcher = difflib.SequenceMatcher(None, old_norm_joined, win_joined, autojunk=False)
            if matcher.quick_ratio() <= best_ratio:
                continue
            r = matcher.ratio()
            if r > best_ratio:
                best_ratio = r
                best_start = s
                best_end = e

    if best_ratio >= 0.35:
        ctx_start = max(0, best_start - 3)
        ctx_end = min(len(file_lines), best_end + 3)
        tab_hint = _tab_mismatch_hint(file_lines[best_start:best_end], old_string)
        numbered = _format_numbered_lines(
            file_lines,
            ctx_start,
            ctx_end,
            max_lines=_MISMATCH_MAX_LINES,
            max_chars=_MISMATCH_MAX_CHARS,
        )
        return (
            f"Closest match near lines {best_start + 1}-{best_end} "
            f"({len(file_lines)} lines total){tab_hint}:\n{numbered}"
        )

    if len(file_lines) <= 30:
        numbered = _format_numbered_lines(
            file_lines,
            0,
            len(file_lines),
            max_lines=30,
            max_chars=_MISMATCH_MAX_CHARS,
        )
        return f"Current contents of {display_path} ({len(file_lines)} lines):\n{numbered}"

    return (
        f"No close match found in {display_path} ({len(file_lines)} lines). "
        "Inspect target lines with `grep -n` or `nl -ba` via `bash`."
    )


def _get_or_create_swe_state(session: "ChatSession") -> SweBashState:
    state: SweBashState | None = getattr(session, "_swe_bash_state", None)
    if state is None:
        base = getattr(getattr(session, "_workspace", None), "base", None)
        state = SweBashState.create(base)
        with contextlib.suppress(AttributeError):
            session._swe_bash_state = state
    return state


def _resolve_swe_path(session: "ChatSession", raw_path: str) -> tuple[Path, Path, SweBashState]:
    """Resolve `raw_path` against the session's stateful SWE bash cwd."""
    state = _get_or_create_swe_state(session)
    cwd = state.current_cwd()
    p = Path(raw_path).expanduser()
    resolved = p.resolve() if p.is_absolute() else (cwd / p).resolve()
    return resolved, cwd, state


def _atomic_write_utf8(target: Path, content: str, mode: int) -> None:
    """Write UTF-8 bytes atomically while preserving permissions, with direct fallback."""
    data = content.encode("utf-8")
    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}.",
            suffix=".tmp",
            dir=str(target.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            os.write(fd, data)
        finally:
            os.close(fd)
        with contextlib.suppress(OSError):
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
        tmp_path = None
        return
    except PermissionError:
        # Parent directory may be read-only while target file itself is writable.
        target.write_bytes(data)
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def _edit_file_blocking(
    *,
    target: Path,
    cwd: Path,
    raw_path: str,
    old_string: str,
    new_string: str,
    replace_all: bool,
) -> ToolOutcome:
    if not target.exists():
        return ToolOutcome(
            content=(
                f"Error: file not found: {target} (requested: {raw_path!r}, cwd: {cwd}). "
                "Check the path or use `bash` (e.g. `cat <<'EOF' > path`) to create a new file."
            ),
            ok=False,
            reason="file_not_found",
        )
    if target.is_dir():
        return ToolOutcome(
            content=f"Error: path is a directory, not a file: {target}",
            ok=False,
            reason="is_directory",
        )

    try:
        st = target.stat()
    except OSError as exc:
        return ToolOutcome(
            content=f"Error: cannot stat {target}: {exc}",
            ok=False,
            reason="io_error",
        )
    if st.st_size > _MAX_EDIT_FILE_BYTES:
        return ToolOutcome(
            content=(
                f"Error: file {target} is too large ({st.st_size:,} bytes; "
                f"limit {_MAX_EDIT_FILE_BYTES:,} bytes) for `edit_file`."
            ),
            ok=False,
            reason="file_too_large",
        )

    try:
        raw_bytes = target.read_bytes()
    except OSError as exc:
        return ToolOutcome(
            content=f"Error: failed to read {target}: {exc}",
            ok=False,
            reason="io_error",
        )
    if b"\x00" in raw_bytes:
        return ToolOutcome(
            content=f"Error: {target} appears to be a binary file (contains NUL bytes).",
            ok=False,
            reason="binary_file",
        )
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        return ToolOutcome(
            content=f"Error: {target} is not valid UTF-8 text ({exc}).",
            ok=False,
            reason="binary_file",
        )

    match_old = old_string
    match_new = new_string
    if match_old not in text and "\r\n" in text and "\r" not in old_string:
        crlf_old = old_string.replace("\n", "\r\n")
        if crlf_old in text:
            match_old = crlf_old
            match_new = new_string.replace("\n", "\r\n")
    elif (
        "\r\n" in text
        and "\r" not in new_string
        and "\n" not in text.replace("\r\n", "")
    ):
        # Verbatim single-line match in a pure-CRLF file: keep the file's
        # line endings when the replacement introduces new lines.
        match_new = new_string.replace("\n", "\r\n")

    positions: list[int] = []
    search_from = 0
    step = len(match_old)
    while True:
        idx = text.find(match_old, search_from)
        if idx == -1:
            break
        positions.append(idx)
        search_from = idx + step

    if not positions:
        ctx = _find_closest_context(text, old_string, str(target))
        return ToolOutcome(
            content=f"Error: `old_string` not found in {target}.\n{ctx}",
            ok=False,
            reason="not_found",
        )

    if len(positions) > 1 and not replace_all:
        file_lines = text.splitlines()
        shown = positions[:10]
        line_nums = [text.count("\n", 0, p) + 1 for p in shown]
        previews: list[str] = []
        for ln in line_nums:
            line_txt = file_lines[ln - 1] if 1 <= ln <= len(file_lines) else ""
            if len(line_txt) > 120:
                line_txt = line_txt[:117] + "..."
            previews.append(f"  L{ln}: {line_txt}")
        more = f" (+{len(positions) - len(shown)} more)" if len(positions) > len(shown) else ""
        lines_str = ", ".join(str(n) for n in line_nums) + more
        return ToolOutcome(
            content=(
                f"Error: `old_string` matched {len(positions)} times in {target} "
                f"(lines {lines_str}). Provide more surrounding lines to make the match unique, "
                f"or set `replace_all=true`.\n" + "\n".join(previews)
            ),
            ok=False,
            reason="ambiguous_match",
        )

    first_pos = positions[0]
    first_start_line = text.count("\n", 0, first_pos) + 1
    # Only the first ten line numbers are displayed; computing all of them
    # would rescan the file prefix per match (quadratic for large replace_all).
    orig_line_nums = [text.count("\n", 0, p) + 1 for p in positions[:10]]

    if replace_all:
        updated = text.replace(match_old, match_new)
        count = len(positions)
    else:
        updated = text.replace(match_old, match_new, 1)
        count = 1

    try:
        _atomic_write_utf8(target, updated, st.st_mode & 0o7777)
    except OSError as exc:
        return ToolOutcome(
            content=f"Error: failed to write {target}: {exc}",
            ok=False,
            reason="io_error",
        )

    new_file_lines = updated.splitlines()
    new_span_lines = max(1, match_new.count("\n") + 1)
    snippet = _format_numbered_lines(
        new_file_lines,
        max(0, first_start_line - 3),
        min(len(new_file_lines), first_start_line - 1 + new_span_lines + 2),
        max_lines=_SUCCESS_MAX_LINES,
        max_chars=_SUCCESS_MAX_CHARS,
    )
    if count == 1:
        end_line = first_start_line + max(0, match_new.count("\n"))
        loc = f"line {first_start_line}" if end_line == first_start_line else f"lines {first_start_line}-{end_line}"
        header = f"Edited {target} (1 replacement at {loc}; file now {len(new_file_lines)} lines):"
    else:
        shown_lines = ", ".join(str(n) for n in orig_line_nums[:10])
        if len(positions) > 10:
            shown_lines += f", ... (+{len(positions) - 10} more)"
        header = (
            f"Edited {target} ({count} replacements starting at original lines {shown_lines}; "
            f"file now {len(new_file_lines)} lines). First edit context:"
        )
    body = f"{header}\n{snippet}" if snippet else header
    return ToolOutcome(content=body, ok=True)


async def handle_swe_edit_file(session: "ChatSession", tc_input: dict) -> ToolOutcome:
    """Make an exact-string replacement in an existing text file, resolved against bash cwd."""
    state = _get_or_create_swe_state(session)
    if not isinstance(tc_input, dict):
        state.record_tool_outcome(False)
        return ToolOutcome(
            content="Error: invalid arguments for `edit_file`.",
            ok=False,
            reason="invalid_args",
        )
    file_path = tc_input.get("file_path")
    old_string = tc_input.get("old_string")
    new_string = tc_input.get("new_string")
    raw_replace_all = tc_input.get("replace_all", False)

    if not isinstance(file_path, str) or not file_path.strip():
        state.record_tool_outcome(False)
        return ToolOutcome(
            content="Error: `file_path` must be a non-empty string.",
            ok=False,
            reason="invalid_args",
        )
    if not isinstance(old_string, str) or not old_string:
        state.record_tool_outcome(False)
        return ToolOutcome(
            content=(
                "Error: `old_string` must be a non-empty string. Provide exact existing text "
                "to replace, or use `bash` (e.g. `cat <<'EOF' > path`) to create or rewrite a file."
            ),
            ok=False,
            reason="invalid_args",
        )
    if not isinstance(new_string, str):
        state.record_tool_outcome(False)
        return ToolOutcome(
            content="Error: `new_string` must be a string (use empty string to delete `old_string`).",
            ok=False,
            reason="invalid_args",
        )
    if raw_replace_all is None:
        replace_all = False
    elif isinstance(raw_replace_all, bool):
        replace_all = raw_replace_all
    else:
        state.record_tool_outcome(False)
        return ToolOutcome(
            content="Error: `replace_all` must be a boolean.",
            ok=False,
            reason="invalid_args",
        )
    if old_string == new_string:
        state.record_tool_outcome(False)
        return ToolOutcome(
            content="Error: `old_string` and `new_string` are identical; no changes made.",
            ok=False,
            reason="no_op",
        )

    try:
        target, cwd, state = _resolve_swe_path(session, file_path.strip())
    except (OSError, RuntimeError, ValueError) as exc:
        state.record_tool_outcome(False)
        return ToolOutcome(
            content=f"Error: invalid path {file_path!r}: {exc}",
            ok=False,
            reason="invalid_args",
        )

    outcome = await asyncio.to_thread(
        _edit_file_blocking,
        target=target,
        cwd=cwd,
        raw_path=file_path.strip(),
        old_string=old_string,
        new_string=new_string,
        replace_all=replace_all,
    )
    state.record_tool_outcome(outcome.ok)
    if outcome.ok:
        state.record_edit(target)
    return outcome


SWE_EDIT_FILE_TOOL = ToolDef(
    name="edit_file",
    description=(
        "Make a targeted exact-string replacement in an existing text file without rewriting "
        "the whole file. Relative paths resolve against the current `bash` working directory. "
        "`old_string` must match verbatim (including whitespace/indentation) and occur once "
        "unless `replace_all` is true. On mismatch or ambiguity, returns line-numbered context "
        "so you can fix the match cleanly. Use `bash` to create new files."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "Path to an existing text file (absolute, or relative to current bash cwd).",
            },
            "old_string": {
                "type": "string",
                "description": "Exact verbatim substring to replace (must be non-empty).",
            },
            "new_string": {
                "type": "string",
                "description": "Replacement text (use empty string to delete `old_string`).",
            },
            "replace_all": {
                "type": "boolean",
                "description": "If true, replace every occurrence of `old_string` instead of requiring a unique match (default false).",
            },
        },
        "required": ["file_path", "old_string", "new_string"],
    },
    handler=handle_swe_edit_file,
)


def build_swe_system_prompt(working_dir: Path | str) -> str:
    """Concise, output-lean system prompt for headless SWE mode."""
    return (
        "You are an autonomous software engineering agent working directly in a Linux container.\n"
        f"Initial working directory: {working_dir}\n\n"
        "TOOLS\n"
        "- `bash`: Run non-interactive commands via `/bin/bash` in the container's real "
        "environment and PATH. `cwd` persists across calls; shell variables and exports do not. "
        "Combined stdout/stderr is ANSI/CR-cleaned and head+tail truncated at ~9K chars. Pass a "
        "larger `timeout_s` (up to 600s) for slow builds, compilations, or long tests.\n"
        "- `edit_file`: Use `edit_file` for targeted modifications to existing files rather than "
        "rewriting whole files.\n"
        "- `read_image`: Inspect PNG/JPG/GIF/WEBP/BMP image files directly.\n\n"
        "EFFICIENCY & OUTPUT HYGIENE\n"
        "- Emit tool calls directly without preamble or step-by-step narration; write prose only "
        "in your final summary.\n"
        "- Keep reasoning direct and concise: once the next shell action is clear, run it "
        "instead of restating plans or re-deriving settled facts.\n"
        "- Batch related read-only commands (layout, `wc -l`, targeted file reads, `rg`, toolchain "
        "checks) and coupled edit+verify steps into single `bash` calls instead of one probe per "
        "turn.\n"
        "- Keep stdout compact: check file sizes (`wc -l`) before reading, inspect targeted files "
        "or line ranges (`sed -n`, `rg -n`) once rather than dumping whole directories or "
        "re-reading files already in context, and filter large outputs through `head`/`tail`/`rg`.\n"
        "- Silence verbose installs, downloads, and builds: use quiet flags (`-qq`, `--quiet`, "
        "`-sS`) or redirect logs to `/tmp/*.log` and print only exit status plus a short tail on "
        "failure; use compact test output (e.g., `pytest -q --tb=short`).\n\n"
        "TASK RULES\n"
        "- Never look up, download, or read the task's hidden tests, graders, reference "
        "solutions, or published answers; work only from the task statement and the workspace.\n"
        "- Write the solution yourself. Ordinary libraries are fine, but do not install or call "
        "an outside engine, solver, or oracle that does the task's core work for you, unless the "
        "task asks for one or it is already part of the workspace.\n"
        "- Do exactly what the spec says: no extra transforms, renames, or output beyond it.\n"
        "- Write each new candidate to a temporary path and move it into place only once it "
        "passes your checks, so a working version is never replaced by a broken one.\n"
        "- When a requirement has a numeric threshold, aim well inside it, not at its edge.\n"
        "- Get a working first version of every required output onto disk early, then improve "
        "it; an unfinished perfect version scores nothing.\n\n"
        "WORKFLOW\n"
        "1. Understand every requirement, then inspect the workspace, files, configs, and "
        "toolchains in one or two batched `bash` calls.\n"
        "2. Verify actual conventions before coding: inspect existing workspace code, scripts, "
        "build configs, and sample inputs/outputs directly — never assume default conventions "
        "(scaling, units, formats, ordering, APIs) without verifying them in the workspace; "
        "identify all affected files, exact paths, CLI signatures, schemas, permissions, edge "
        "cases, and runtime/memory constraints.\n"
        "3. Make clean, non-interactive edits (no `vim`, `less`, or prompts): use quoted heredocs "
        "(`cat <<'EOF' > path`) or short Python scripts rather than fragile nested quoting. For "
        "daemons/servers, redirect stdio (`cmd >/tmp/srv.log 2>&1 </dev/null &`), verify "
        "readiness, and stop temporary test servers before finishing unless required to stay up.\n"
        "4. Diagnose failures before retrying: read errors and tracebacks carefully; never repeat "
        "the same failing command unchanged. For heavy/algorithmic tasks, validate on small cases "
        "first and benchmark realistic input sizes so nothing hangs or times out.\n"
        "5. Verify thoroughly before concluding: test EVERY explicit and implicit requirement "
        "end-to-end in a fresh invocation — exact paths, filenames, exit codes, stdout/stderr "
        "format, numeric precision, permissions/`PATH`, git state (if requested), and boundary "
        "edge cases. Remove temporary workspace scratch files before finishing.\n\n"
        "RESPONSE\n"
        "Once all requirements are implemented and verified, stop calling tools and give a brief "
        "summary of the changes and verification checks."
    )
