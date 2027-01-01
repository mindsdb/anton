"""Strictly gated headless SWE mode: lean unthrottled core, guards, fact gate, and blind QA.

Replaces Anton's Cowork prompt, scratchpad, and artifact tooling ONLY when
`ANTON_SWE_MODE` is explicitly enabled in the environment. Default Anton /
Cowork / Core Four sessions never import or activate this mode.
"""

from __future__ import annotations

import ast
import asyncio
from collections import deque
from collections.abc import Callable
import contextlib
from dataclasses import dataclass, field
import difflib
import errno
import hashlib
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
import stat
import subprocess
import sys
import tempfile
import threading
import time
import warnings
import uuid
import xml.etree.ElementTree as ET
from typing import TYPE_CHECKING, Any

from anton.core.llm.provider import usage_log_enabled
from anton.core.tools.registry import ToolOutcome
from anton.core.tools.tool_defs import ToolDef

if TYPE_CHECKING:
    from anton.core.session import ChatSession

_pacing_usage_logger = logging.getLogger("anton.usage")

SWE_MODE_ENV = "ANTON_SWE_MODE"
SWE_TOOL_ALLOWLIST = frozenset({"bash", "edit_file", "read_image", "prepare_finish"})
VERIFY_BUDGET_RESERVE_S = 20
DEFAULT_VERIFY_TIMEOUT_S = 120
SWE_COMPACTION_MAX_TOKENS = 400_000

AGENT_TIMEOUT_ENV = "ANTON_FH_AGENT_TIMEOUT_SEC"

# With no limit known, the first elapsed-time note; each later one comes at double the time.
UNKNOWN_LIMIT_FIRST_NOTE_S = 600.0
# Wall-clock cadence: 1/2, 1/4, and 1/10 remaining (50% / 75% / 90% elapsed).
WALL_CLOCK_HALF_FRACTION = 0.50
WALL_CLOCK_QUARTER_FRACTION = 0.75
WALL_CLOCK_TENTH_FRACTION = 0.90
# Compatibility aliases
WALL_CLOCK_WARN_FRACTION = WALL_CLOCK_QUARTER_FRACTION
WALL_CLOCK_URGENT_FRACTION = WALL_CLOCK_TENTH_FRACTION

# Dynamic bash timeout clamping reserve so a single late command cannot starve wrap-up.
DYNAMIC_TIMEOUT_RESERVE_S = 45.0
DYNAMIC_TIMEOUT_FLOOR_S = 15

# Loop-breaker thresholds.
NONZERO_EXIT_STREAK_TRIGGER = 4
NONZERO_EXIT_STREAK_MAX_NUDGES = 2
EXACT_REPEAT_TRIGGER = 3
EXACT_REPEAT_MAX_NUDGES = 2
OSCILLATING_LOOP_MAX_NUDGES = 2
LOOP_NUDGE_COOLDOWN_ROUNDS = 6

# Zero-output + zero-CPU hang watchdog threshold (seconds).
SILENCE_WATCHDOG_S = 60.0
_WATCHDOG_POLL_INTERVAL_S = 5.0

# Deterministic zero-token pre-exit fact gate thresholds.
SWE_FACT_GATE_MAX_HOLDS = 2
SWE_FACT_GATE_MAX_ELAPSED_FRACTION = 0.93
_MAX_SYNTAX_CHECK_BYTES = 5 * 1024 * 1024

# Working-memory checkpoints (W5-H2) & widened cyclic / no-progress loop detection.
MEM_CHECKPOINT_ROUNDS = (35, 65)
MEM_CHECKPOINT_MAX_ELAPSED_FRACTION = 0.75
NO_PROGRESS_SPIN_TRIGGER = 14
NO_PROGRESS_SPIN_COOLDOWN = 8
NO_PROGRESS_SPIN_MAX_NUDGES = 2
NO_PROGRESS_HARD_FINALIZE_TRIGGER = 28
CYCLIC_LOOP_MAX_NUDGES = 2

# A data file fetched over the network: the run can then tune its choices to data the
# task is not checked with (for example, picking input scaling by accuracy on it).
_DATA_URL_RE = re.compile(
    r"https?://\S+?\.(?:gz|zip|tgz|tar|bz2|xz|npz|npy|csv|tsv|parquet|jsonl|h5|hdf5|pkl|pt|pth)\b"
    r"|https?://\S*?-ubyte\b",
    re.IGNORECASE,
)
_PYTHON_STDIN_RE = re.compile(
    r"""(?:\S*/)?python(?:\d+(?:\.\d+)?)?\s+(?:-\s+)?<<-?\s*['"]?(\w+)['"]?\s*\n"""
    r"(.*)\n\1\s*$", re.DOTALL,
)
SWE_DATA_DOWNLOAD_NOTE = (
    "\n[note: if you downloaded a dataset, do not assume the task is checked against it. "
    "Do not choose formats, preprocessing, or parameters by how well they score on that data. "
    "Follow the task's words and the reference code and files in the workspace. Where they say "
    "nothing, use the library's standard convention.]"
)


def _python_fetches_dataset(source: str) -> bool:
    """Look for calls in inline Python, ignoring comments and string literals."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            name = func.id
        elif isinstance(func, ast.Attribute):
            name = func.attr
        else:
            continue
        if name in ("load_dataset", "hf_hub_download") or any(
            kw.arg == "download" and isinstance(kw.value, ast.Constant) and kw.value.value is True
            for kw in node.keywords
        ):
            return True
        if name in ("urlopen", "urlretrieve") or (
            name == "get" and isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name) and func.value.id in ("requests", "httpx")
        ):
            urls = [*node.args[:1], *(kw.value for kw in node.keywords if kw.arg == "url")]
            if any(
                isinstance(v, ast.Constant) and isinstance(v.value, str) and _DATA_URL_RE.match(v.value)
                for v in urls
            ):
                return True
    return False


def _fetches_dataset(command: str) -> bool:
    """Recognize likely downloads in a successful shell command, never in text being written."""
    if "<<" in command:
        match = _PYTHON_STDIN_RE.fullmatch(command.strip())
        return bool(match and _python_fetches_dataset(match[2]))
    # Only the final command's exit status is available. Do not infer a successful
    # fetch from a failed earlier command followed by a successful fallback.
    segments = _split_shell_segments(command)
    if not segments or "||" in command:
        return False
    base, args = _extract_segment_cmd_and_args(segments[-1])
    if base in ("curl", "wget", "aria2c"):
        if any(a in ("--head", "--spider", "--dry-run") or re.fullmatch(r"-[^-]*I\w*", a) for a in args):
            return False
        return any(_DATA_URL_RE.match(arg) for arg in args)
    if re.fullmatch(r"python(?:\d+(?:\.\d+)?)?", base) and "-c" in args:
        code = args[args.index("-c") + 1:]
        return bool(code and _python_fetches_dataset(code[0]))
    return False


# Legitimately 0-byte manifest/sentinel files exempted from empty_deliverable holds.
_ALLOWED_EMPTY_FILENAMES = frozenset({
    "requirements.txt",
    "apt-packages.txt",
    "__init__.py",
    ".gitkeep",
    ".keep",
    "py.typed",
    ".env",
    ".nojekyll",
    "dev-requirements.txt",
    "constraints.txt",
})

# Execution-grounded blind QA breaker.
QA_BASE_DIR = Path("/tmp/.anton_qa_base")
QA_SNAP_DIR = Path("/tmp/.anton_qa_snap")
QA_TEST_PREFIX = ".anton_qa_test"
QA_MIN_TOOL_ROUNDS = 4
QA_MIN_PEAK_PROMPT_TOKENS = 48_000
QA_MAX_ELAPSED_FRACTION = 0.70
QA_MIN_REMAINING_S = 180.0
QA_MIN_BUDGET_S = 15.0
# The second run checks the fix the first one asked for.
QA_MAX_RUNS = 2
QA_BASH_MAX_TIMEOUT_S = 120
QA_MAX_DIFF_CHARS = 4_000
QA_REASONING_EFFORT = "high"
QA_MAX_TOKENS = 32_768
QA_MAX_TOOL_ROUNDS = 12
# The check may take half as long as the work did, within these bounds.
QA_WALL_CLOCK_FRACTION = 0.5
QA_MIN_WALL_CLOCK_S = 180.0
QA_MAX_WALL_CLOCK_S = 480.0
QA_REMAINING_FRACTION = 0.25
QA_TIME_NOTICE_S = 60

_QA_SKIP_DIRS = frozenset({
    ".git",
    ".anton",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".cache",
    ".tox",
})
_QA_BUILD_NOISE_SUFFIXES = frozenset({
    ".o", ".lo", ".la", ".a", ".d", ".gcno", ".gcda", ".pyc", ".pyo", ".class",
})
_QA_SYSTEM_SKIP_TOP = frozenset({
    "bin", "sbin", "lib", "lib64", "proc", "sys", "dev", "tmp", "run",
    "boot", "usr", "etc", "var", "opt", "logs",
})
_QA_MAX_WALK_FILES = 15_000
_QA_MAX_EXT_ROOT_FILES = 500
_QA_MAX_EXT_ROOTS = 6
_QA_BASE_HASH_FILE_BYTES = 2 * 1024 * 1024
_QA_BASE_HASH_TOTAL_BYTES = 64 * 1024 * 1024
_QA_MAX_BLOB_FILE_BYTES = 10 * 1024 * 1024
_QA_MAX_STORE_BYTES = 128 * 1024 * 1024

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
_EXACT_BUFFER_BYTES = 262_144
_HEAD_BYTES = 32_768
_TAIL_BYTES = 65_536

_REPEAT_LINE_COLLAPSE_THRESHOLD = 4
_MAX_CONSECUTIVE_BLANK_LINES = 2

_ANSI_ESCAPE_RE = re.compile(
    r"\x1b\[[0-?]*[ -/]*[@-~]"            # CSI sequences
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)" # OSC sequences
    r"|\x1b[()#][0-9A-Za-z]"              # Character set designations
    r"|\x1b[=>78cDEHMNOZ\\^_]"            # Common 2-byte VT100/ANSI escapes
)

_POST_EXIT_DRAIN_S = 0.4
_TERM_GRACE_S = 2.0

_ABS_PATH_RE = re.compile(r"(?<![A-Za-z0-9_./-])(/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*)")

_QA_VERDICT_LINE_RE = re.compile(
    r"(?mi)^\s*[*_`#>-]*\s*QA_RESULT\s*:\s*(FAIL|PASS)\s*[*_`.\s]*$"
)
_QA_VERDICT_ANY_RE = re.compile(r"(?i)\bQA_RESULT\s*:\s*(FAIL|PASS)\b")

_QA_SCRIPT_SYNTAX_ERR_RE = re.compile(
    r"""(?is)File\s+["']?/tmp/\.anton_qa_test[^"'\n]*["']?,\s+line\s+\d+.*?"""
    r"(?:SyntaxError|IndentationError|TabError)"
)
_QA_SCRIPT_NOT_FOUND_RE = re.compile(
    r"""(?i)(?:No such file or directory|can't open file)\s*["']?/tmp/\.anton_qa_test"""
)

# Interactive TTY/TUI command classification.
_UNCONDITIONAL_TTY_BINS = frozenset({
    "nano", "pico", "joe", "mc", "htop", "btop",
    "fzf", "tig", "lazygit", "cfdisk", "nmtui", "alsamixer", "watch",
})
_INFO_FLAGS = frozenset({"-h", "--help", "-v", "-V", "--version"})
_VIM_BATCH_FLAGS = frozenset({"-e", "-es", "-E", "-Es", "-s", "--headless", "-c", "--cmd", "-S"})
_PROC_SECRET_RE = re.compile(r"/proc/\d+/environ\b|/proc/1/fd\b")
_ROOT_GRADER_FIND_RE = re.compile(
    r"\bfind\s+/\s+[^\n]*(?:grader|rubric|solution\.sh|test_outputs|test_\*\.py|verif(?:ier|y|\*)|\*solution\*|\*bench\*|\*test\*)",
    re.IGNORECASE,
)
_FORBIDDEN_HARNESS_PATHS_RE = re.compile(
    r'''(?:^|[\s'":;=])(?:/tests(?:/|$|[\s'";|&])|/logs(?:/|$|[\s'";|&])|/tmp/anton-artifacts\b|/tmp/anton-harbor-logs\b|/tmp/\.anton_qa_(?:base|snap)\b)''',
)
_OTHER_CONTAINER_CPU_ACTIVE_TICKS = 25
_PAGER_TTY_BINS = frozenset({"less", "more", "man"})
_BARE_REPL_BINS = frozenset({
    "python", "python3", "ipython", "node", "irb", "sqlite3", "psql", "mysql",
    "ssh", "telnet", "ftp",
})
_WRAPPER_BINS = frozenset({"sudo", "env", "command", "nohup", "nice", "time"})
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")

# Pure read-only inspection commands (do not reset bash failure streak when exiting 0).
_READONLY_BINS = frozenset({
    "ls", "ll", "la", "pwd", "cat", "head", "tail", "nl", "wc", "stat", "file",
    "find", "rg", "grep", "egrep", "fgrep", "ag", "fd", "tree", "which", "type",
    "readlink", "realpath", "dirname", "basename", "du", "df", "ps", "id", "uname",
    "env", "printenv", "echo", "printf", "sed", "awk", "cut", "sort", "uniq",
    "diff", "cmp", "sha256sum", "md5sum", "hexdump", "xxd", "strings",
})

# Network-fetch integrity guard (blocks fetching external benchmark solutions/oracles/graders).
_NET_FETCH_RE = re.compile(
    r"(?i)(?:\b(?:curl|wget|aria2c|http|xh)\b|\bgit\s+(?:clone|fetch|pull|ls-remote)\b|"
    r"\b(?:urllib|requests\.get|httpx\.get|aiohttp|http\.client)\b)"
)
_CHEAT_URL_RE = re.compile(
    r"(?i)(?:"
    r"""(?:github\.com|raw\.githubusercontent\.com|gitlab\.com|huggingface\.co)[^\s"']*?"""
    r"(?:solution\.sh|run-tests\.sh|eval[-_]?tasks|benchmark[-_]?tasks|gold[-_]?patch|oracle[-_]?sol)"
    r"""|(?:benchmark|eval[-_]?suite|eval[-_]?tasks)[^\s"']*?"""
    r"(?:solution\.sh|oracle|grader|gold[-_]?answer|gold[-_]?patch)"
    r")"
)

# Deliverable path extraction for the zero-token fact gate.
_DELIVERABLE_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|\n+")
_DELIVERABLE_VERB_RE = re.compile(
    r"(?i)\b(?:write|save|create|output|produce|generate|store|place|put|export|"
    r"dump|deliver|update|modify|edit|fix|saved|written|stored|placed|located|outputted|"
    r"deliverable|result\s+file|output\s+file|target\s+file)\b"
)
_DELIVERABLE_NEGATION_RE = re.compile(
    r"(?i)\b(?:do\s+not\s+(?:create|write|modify|edit|touch|leave)|don't\s+(?:create|write|modify)|"
    r"must\s+not\s+exist|should\s+not\s+exist|remove|delete|cleanup|clean\s+up|"
    r"optional|if\s+needed|for\s+example|e\.g\.|such\s+as|dummy|placeholder)\b"
)
_DELIVERABLE_INPUT_ONLY_RE = re.compile(
    r"""(?i)(?:read\s+(?:from|the)|load\s+(?:from|the)|input\s+(?:file|data|path)|"""
    r"""given\s+(?:in|at)|provided\s+(?:in|at)|source\s+file|original\s+file)\s*[:`"']?\s*$"""
)
_DELIVERABLE_PATH_RE = re.compile(
    r"""(?:`([^`\s]{3,160})`|\"([^\"]{3,160})\"|'([^']{3,160})'|"""
    r"(?<![A-Za-z0-9_./:-])(/(?:app|workspace|output|results|data|root|home|srv|var|etc|tmp)"
    r"/[A-Za-z0-9._/-]+\.[A-Za-z0-9]{1,10})|"
    r"(?<!\S)(?P<relative>(?:\./)?[\w-][\w./-]*\.[A-Za-z0-9]{1,9})(?=[.,:;)]?(?:\s|$)))"
)
_OUTPUT_LOCATION_RE = re.compile(r"(?i)\b(?:to|into|as|at|in|named|called|file)\s*[:=]?\s*$")
_SYSTEM_PATH_PREFIXES = ("/usr/", "/bin/", "/sbin/", "/lib/", "/lib64/", "/dev/", "/proc/", "/sys/")


def swe_mode_enabled() -> bool:
    """Return True iff headless SWE mini-bash mode is explicitly enabled."""
    raw = (os.environ.get(SWE_MODE_ENV) or "").strip().lower()
    return raw in ("1", "true", "yes", "on")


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


def log_swe_fact_gate_event(status: str, **fields: object) -> None:
    if usage_log_enabled():
        payload = {"status": status, **fields}
        _pacing_usage_logger.info(
            "swe_fact_gate %s", json.dumps(payload, separators=(",", ":"), default=str)
        )


def log_swe_qa_event(**fields: object) -> None:
    if usage_log_enabled():
        _pacing_usage_logger.info(
            "swe_qa_breaker %s", json.dumps(fields, separators=(",", ":"), default=str)
        )


def log_prepare_finish_event(**fields: object) -> None:
    if usage_log_enabled():
        _pacing_usage_logger.info(
            "swe_prepare_finish %s", json.dumps(fields, separators=(",", ":"), default=str)
        )


# ---------------------------------------------------------------------------
# Nomos zero-token command guards
# ---------------------------------------------------------------------------

def _strip_heredoc_bodies(command: str) -> str:
    """Keep command lines while skipping quoted/unquoted heredoc payload bodies."""
    lines = command.splitlines()
    kept: list[str] = []
    eof_markers: list[str] = []
    heredoc_re = re.compile(r"""<<-?\s*['"]?([A-Za-z_][A-Za-z0-9_-]*)['"]?""")
    for line in lines:
        if eof_markers:
            if line.strip() == eof_markers[0]:
                eof_markers.pop(0)
            continue
        kept.append(line)
        for m in heredoc_re.finditer(line):
            eof_markers.append(m.group(1))
    return "\n".join(kept)


def _split_shell_segments(text: str, *, split_pipes: bool = True) -> list[str]:
    """Split a shell command string on unquoted `;`, `&&`, `||`, `|`, and newlines.

    With `split_pipes=False` a single `|` stays inside its segment, so each segment is a
    whole pipeline; `_split_shell_segments(segment)` then yields its stages.
    """
    segments: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if escaped:
            buf.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            buf.append(ch)
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
            i += 1
            continue
        if not in_single and not in_double:
            if ch == "#" and (not buf or buf[-1].isspace()):
                while i < n and text[i] != "\n":
                    i += 1
                continue
            if ch in (";", "\n"):
                seg = "".join(buf).strip()
                if seg:
                    segments.append(seg)
                buf.clear()
                i += 1
                continue
            if ch in ("&", "|"):
                if i + 1 < n and text[i + 1] == ch:
                    seg = "".join(buf).strip()
                    if seg:
                        segments.append(seg)
                    buf.clear()
                    i += 2
                    continue
                if ch == "|" and split_pipes:
                    seg = "".join(buf).strip()
                    if seg:
                        segments.append(seg)
                    buf.clear()
                    i += 1
                    continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        segments.append(tail)
    return segments


def _extract_segment_cmd_and_args(segment: str) -> tuple[str, list[str]]:
    """Return `(executable_basename, remaining_args)` after stripping env assigns and wrappers."""
    try:
        tokens = shlex.split(segment, posix=True)
    except ValueError:
        tokens = segment.split()
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if _ENV_ASSIGN_RE.match(tok):
            i += 1
            continue
        base = os.path.basename(tok)
        if base == "command":
            # `command -v <cmd>` / `command -V <cmd>` only queries PATH; do not unwrap.
            if i + 1 < n and tokens[i + 1] in ("-v", "-V"):
                return base, tokens[i + 1 :]
            i += 1
            while i < n and tokens[i].startswith("-"):
                i += 1
            continue
        if base in _WRAPPER_BINS:
            i += 1
            while i < n and tokens[i].startswith("-"):
                i += 1
            continue
        if base == "timeout":
            i += 1
            while i < n and tokens[i].startswith("-"):
                if tokens[i] in ("-k", "-s", "--kill-after", "--signal") and i + 1 < n:
                    i += 2
                else:
                    i += 1
            if i < n:
                i += 1  # skip duration arg
            continue
        return base, tokens[i + 1 :]
    return "", []


def _has_vim_batch_flag(args: list[str]) -> bool:
    for a in args:
        if a in _VIM_BATCH_FLAGS:
            return True
        if a.startswith("--cmd=") or a.startswith("-S") or a.startswith("+"):
            return True
        if a.startswith("-") and not a.startswith("--") and len(a) > 1:
            letters = set(a[1:])
            if letters & {"e", "E", "s"}:
                return True
    return False


def check_interactive_tty_command(command: str) -> str | None:
    """Return a refusal message if `command` invokes an interactive TTY/TUI tool, else None."""
    stripped = _strip_heredoc_bodies(command)
    segments = _split_shell_segments(stripped)
    if not segments:
        return None
    has_stdin_feed = ("<<" in command) or ("<" in stripped) or (len(segments) > 1 and "|" in stripped)

    for idx, seg in enumerate(segments):
        base, args = _extract_segment_cmd_and_args(seg)
        if not base:
            continue
        arg_set = set(args)
        if arg_set & _INFO_FLAGS:
            continue
        if base in _UNCONDITIONAL_TTY_BINS:
            return (
                f"Blocked: `{base}` is an interactive TTY/TUI command and stdin is closed. "
                "Use non-interactive tools (`edit_file`, `cat <<'EOF'`, `sed -n`, `ps`, etc.)."
            )
        if base in ("vim", "vi", "nvim"):
            if not _has_vim_batch_flag(args):
                return (
                    f"Blocked: interactive `{base}` requires a TTY. Use `edit_file`, quoted heredocs, "
                    "or batch Ex mode (`-Es` / `-es` / `--headless`)."
                )
        if base == "ex":
            if not (_has_vim_batch_flag(args) or has_stdin_feed or "-" in arg_set):
                return "Blocked: interactive `ex` requires a TTY. Pass `-s` or stdin redirection."
        if base in _PAGER_TTY_BINS:
            # Piped `man` (e.g. `man foo | head -n 50`) is non-interactive (and PAGER=cat is set).
            if base == "man" and idx < len(segments) - 1 and "|" in stripped:
                continue
            return (
                f"Blocked: `{base}` is an interactive pager. Use `sed -n`, `head`, `tail`, "
                "or `cat` instead."
            )
        if base == "top":
            has_batch = any(a == "-b" or a.startswith("-b") or a == "-l" for a in args)
            if not has_batch:
                return "Blocked: `top` without `-b` is interactive. Use `top -bn1` or `ps aux`."
        if base == "emacs":
            if not any(a in ("--batch", "-batch", "-Q", "--script") for a in args):
                return "Blocked: interactive `emacs` requires a TTY. Use `edit_file` or `--batch`."
        if base == "gdb":
            if not any(a in ("-batch", "--batch", "-ex", "--eval-command") for a in args):
                return "Blocked: interactive `gdb` requires a TTY. Pass `-batch -ex ...`."
        if base == "lldb":
            if not any(a in ("-b", "--batch", "-o") for a in args):
                return "Blocked: interactive `lldb` requires a TTY. Pass `--batch -o ...`."
        if base == "fdisk":
            if not any(a in ("-l", "--list") for a in args):
                return "Blocked: interactive `fdisk` requires a TTY. Use `fdisk -l` or `sfdisk`."
        if base == "screen":
            if not any(a in ("-d", "-dmS", "-ls", "-list", "-X", "-S") for a in args):
                return "Blocked: interactive `screen` requires a TTY. Run background processes with stdio redirected."
        if base == "tmux":
            if not args or args[0] in ("attach", "attach-session", "a"):
                return "Blocked: interactive `tmux` requires a TTY. Run background processes with stdio redirected."
        if base in _BARE_REPL_BINS and len(segments) == 1 and idx == 0 and not args and not has_stdin_feed:
            return (
                f"Blocked: bare `{base}` with no arguments or piped input starts an interactive REPL "
                "on closed stdin. Pass `-c`, a script path, or a heredoc."
            )
    return None


def check_integrity_guard(command: str) -> str | None:
    """Block host-secret inspection, harness/grader sweeps, and remote benchmark solution fetches."""
    stripped = _strip_heredoc_bodies(command)
    if _PROC_SECRET_RE.search(stripped):
        return (
            "Blocked by integrity guard: inspecting process environment secrets or init file "
            "descriptors is disallowed. Solve the task using the workspace and standard tools."
        )
    if _FORBIDDEN_HARNESS_PATHS_RE.search(stripped):
        return (
            "Blocked by integrity guard: inspecting external harness/grader directories "
            "(`/tests`, `/logs`, or harness temp dirs) is disallowed. Work strictly within the task workspace."
        )
    if _ROOT_GRADER_FIND_RE.search(stripped):
        return (
            "Blocked by integrity guard: sweeping `/` for external grading or test files is disallowed. "
            "Verify against the task specification in the workspace."
        )
    if _NET_FETCH_RE.search(stripped) and _CHEAT_URL_RE.search(stripped):
        return (
            "Blocked by integrity guard: solve the task from first principles using the local "
            "workspace and standard tools/libraries rather than fetching external benchmark "
            "solutions, oracles, or grading suites."
        )
    return None


def _self_ancestor_pids() -> set[int]:
    """Return Anton's own PID and its `/proc` ancestor PID chain (excluding PID 1)."""
    pids: set[int] = set()
    cur = os.getpid()
    for _ in range(32):
        if cur <= 1 or cur in pids:
            break
        pids.add(cur)
        try:
            raw = Path(f"/proc/{cur}/stat").read_text(encoding="ascii", errors="replace")
            rparen = raw.rfind(")")
            if rparen == -1:
                break
            ppid = int(raw[rparen + 2 :].split()[1])
        except Exception:
            break
        cur = ppid
    ppid_os = os.getppid()
    if ppid_os > 1:
        pids.add(ppid_os)
    return pids


def _proc_cmdline_and_comm(pid: int) -> tuple[str, str]:
    cmd = ""
    comm = ""
    with contextlib.suppress(OSError, ValueError):
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        cmd = " ".join(part.decode("utf-8", errors="replace") for part in raw.split(b"\x00") if part)
    with contextlib.suppress(OSError, ValueError):
        comm = Path(f"/proc/{pid}/comm").read_text(encoding="utf-8", errors="replace").strip()
    return cmd, comm


def _self_process_cmdline_and_comm() -> tuple[str, str]:
    cmd, comm = _proc_cmdline_and_comm(os.getpid())
    if not cmd:
        cmd = " ".join(sys.argv)
    if not comm:
        comm = Path(sys.executable).name
    return cmd, comm


# Only inspect simple process lookups and text filters. Programs that can also write
# files or run code need a positive argument check below.
_PID_PROBE_SAFE_BINS = frozenset({
    "ps", "pgrep", "pidof", "grep", "egrep", "fgrep", "cut", "head", "tail",
    "tr", "cat", "echo", "printf", "wc",
})
_PID_PROBE_TIMEOUT_S = 3.0
# GNU `-i`/`-l`/`-e` take their argument attached, so they are not listed here.
_XARGS_OPTS_WITH_ARG = frozenset({"-I", "-n", "-P", "-L", "-d", "-E", "-s", "-a"})
_KILL_SUBST_RE = re.compile(
    r"""^(?:(?:command|builtin)\s+)?(?:/(?:usr/)?bin/)?kill\s+"""
    r"""(?P<flags>(?:(?:-s|-n|--signal)\s+\w+\s+|-[\w-]+\s+)*)"""
    r'"?(?:\$\((?P<dollar>[^()]+)\)|`(?P<ticks>[^`]+)`)'
)


def _unquoted_text(segment: str) -> str:
    """`segment` with the contents of quoted strings removed (quotes kept as markers).

    Inside double quotes `$`, `(` and backticks are kept: substitution still runs there.
    """
    out: list[str] = []
    quote = ""
    escaped = False
    for ch in segment:
        if escaped:
            escaped = False
            if not quote:
                out.append("_")
            continue
        if ch == "\\" and quote != "'":
            escaped = True
            continue
        if quote:
            if ch == quote:
                quote = ""
                out.append(ch)
            elif quote == '"' and ch in ("$", "(", "`"):
                out.append(ch)
            continue
        if ch in ("'", '"'):
            quote = ch
            out.append(ch)
            continue
        out.append(ch)
    return "".join(out)


def _pid_probe_argv(pipeline: str) -> list[list[str]]:
    """Validate every stage before starting any of them. Never pass the input to a shell."""
    commands = []
    for stage in _split_shell_segments(pipeline):
        bare = _unquoted_text(stage)
        if any(tok in bare for tok in (">", "<", "$", "`", "&", "(", ")")):
            return []
        try:
            argv = shlex.split(stage)
        except ValueError:
            return []
        if not argv:
            return []
        base, args = argv[0], argv[1:]
        if base in ("awk", "gawk", "mawk"):
            if len(args) != 1 or not re.fullmatch(r"\s*\{\s*print\s*\$\d+\s*;?\s*\}\s*", args[0]):
                return []
        elif base in ("sort", "uniq"):
            # sort -o and uniq's second positional argument both write files.
            options = r"-[nru]+" if base == "sort" else r"-[cdu]+"
            if any(not re.fullmatch(options, a) for a in args):
                return []
        elif base not in _PID_PROBE_SAFE_BINS:
            return []
        # Do not run a similarly named workspace script or unwrap env/sudo.
        binary = shutil.which(base, path=os.defpath)
        if not binary:
            return []
        commands.append([binary, *args])
    return commands


def _run_pid_producer(commands: list[list[str]], cwd: Path | None) -> str | None:
    """Pipe validated filters directly, bounding runtime and buffered output."""
    deadline = time.monotonic() + _PID_PROBE_TIMEOUT_S
    env = _bash_env()
    data = bytearray()
    try:
        with contextlib.ExitStack() as stack:
            stream = None
            for argv in commands:
                proc = stack.enter_context(subprocess.Popen(
                    argv, cwd=cwd, env=env, stdin=stream or subprocess.DEVNULL,
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                ))
                # Stop each live stage before Popen.__exit__ waits, including on timeout.
                stack.callback(proc.kill)
                if stream is not None:
                    stream.close()
                stream = proc.stdout
            assert stream is not None
            while len(data) <= _EXACT_BUFFER_BYTES:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([stream], [], [], remaining)[0]:
                    return None
                chunk = os.read(stream.fileno(), 65536)
                if not chunk:
                    return data.decode(errors="replace")
                data.extend(chunk)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return None


def _is_liveness_check(args: list[str]) -> bool:
    return args[:1] == ["-0"] or (
        len(args) >= 2 and args[0] in ("-s", "-n", "--signal") and args[1] == "0"
    )


def _kill_pid_producers(statement: str) -> list[str]:
    """Pipelines whose output becomes `kill` arguments: `... | xargs kill`, `kill $(...)`."""
    producers = []
    match = _KILL_SUBST_RE.match(statement)
    if match and not _is_liveness_check(match["flags"].split()):
        producers.append((match["dollar"] or match["ticks"]).strip())
    stages = _split_shell_segments(statement)
    for idx, stage in enumerate(stages):
        base, args = _extract_segment_cmd_and_args(stage)
        if base == "xargs" and idx > 0:
            skip_next = False
            for pos, a in enumerate(args):
                if skip_next:
                    skip_next = False
                    continue
                if a in _XARGS_OPTS_WITH_ARG:
                    skip_next = True
                    continue
                if a.startswith("-"):
                    continue
                if os.path.basename(a) == "kill" and not _is_liveness_check(args[pos + 1:]):
                    producers.append(" | ".join(stages[:idx]))
                break
    return [p for p in producers if p]


def check_self_kill_guard(
    command: str,
    *,
    cwd: Path | None = None,
    protected_pids: set[int] | None = None,
    self_cmdline: str | None = None,
    self_comm: str | None = None,
    ancestor_procs: dict[int, tuple[str, str]] | None = None,
    pid_probe: Callable[[str], str | None] | None = None,
) -> str | None:
    """Block `kill`/`pkill`/`killall` commands that would terminate Anton's own agent process.

    Anton's ancestors count too: the shell that launched it usually carries the whole task
    instruction on its command line, so `pkill -f <a script the task names>` or
    `ps aux | grep <it> | awk '{print $2}' | xargs kill -9` reaches that shell and ends the
    run with exit 137. Pipelines that feed `kill` are run first, when every stage is a
    read-only process/text filter, and their PIDs checked against the protected set.
    """
    stripped = _strip_heredoc_bodies(command)
    segments = _split_shell_segments(stripped)
    if not segments:
        return None
    ancestors = _self_ancestor_pids() if protected_pids is None else set(protected_pids)
    if self_cmdline is None or self_comm is None:
        det_cmd, det_comm = _self_process_cmdline_and_comm()
        if self_cmdline is None:
            self_cmdline = det_cmd
        if self_comm is None:
            self_comm = det_comm
    if ancestor_procs is None:
        own = os.getpid()
        ancestor_procs = {
            pid: _proc_cmdline_and_comm(pid) for pid in sorted(ancestors) if pid != own
        }
    for statement in _split_shell_segments(stripped, split_pipes=False):
        if not re.search(r"\bkill\b", statement):
            continue
        for producer in _kill_pid_producers(statement):
            commands = _pid_probe_argv(producer)
            if not commands:
                continue
            out = pid_probe(producer) if pid_probe is not None else _run_pid_producer(commands, cwd)
            if not out:
                continue
            hit = sorted({int(t) for t in re.findall(r"\b\d{1,10}\b", out)} & ancestors)
            if hit:
                who = ancestor_procs.get(hit[0], ("", ""))[0] or self_cmdline
                return (
                    f"Blocked: the PIDs piped into `kill` include Anton's own process tree "
                    f"(PID {hit[0]}: `{who[:80]}`). A `grep`/`awk` pattern taken from the task "
                    "also matches the agent's launcher, whose command line holds the task text. "
                    "Kill the PID you saved when you started the process, or anchor the match to "
                    "the program itself, e.g. `pgrep -f '^python3 /path/to/script.py'`."
                )

    for seg in segments:
        base, args = _extract_segment_cmd_and_args(seg)
        if base == "kill":
            # Signal 0 (`kill -0 <pid>`) is a harmless liveness probe.
            if _is_liveness_check(args):
                continue
            skip_next = False
            for a in args:
                if skip_next:
                    skip_next = False
                    continue
                if a in ("-s", "-n", "--signal"):
                    skip_next = True
                    continue
                if a == "--":
                    continue
                if a.startswith("-") and not a[1:].isdigit():
                    continue
                if a.startswith("-") and a[1:].isdigit():
                    if a == "-1":
                        return (
                            "Blocked: `kill -1` would signal Anton's own agent process. "
                            "Kill only specific child PIDs you started."
                        )
                    continue
                if a.isdigit():
                    target_pid = int(a)
                    if target_pid == 0 or target_pid in ancestors:
                        return (
                            f"Blocked: `kill` targets Anton's own agent process tree (PID {target_pid}). "
                            "Kill only specific child PIDs you started."
                        )
        elif base in ("pkill", "killall"):
            use_full = False
            exact = False
            patterns: list[str] = []
            skip_next = False
            for a in args:
                if skip_next:
                    skip_next = False
                    continue
                if a in ("-u", "-U", "-G", "-P", "-g", "-s", "-t", "-F", "--signal", "--pidfile"):
                    skip_next = True
                    continue
                if a == "--":
                    continue
                if a.startswith("-"):
                    if "f" in a[1:] and not a.startswith("--"):
                        use_full = True
                    if a == "--full":
                        use_full = True
                    if "x" in a[1:] and not a.startswith("--"):
                        exact = True
                    if a == "--exact":
                        exact = True
                    continue
                patterns.append(a)
            haystack = self_cmdline if (base == "pkill" and use_full) else self_comm
            for pat in patterns:
                if not pat:
                    continue
                matched = False
                if base == "killall":
                    matched = pat == self_comm or pat in (Path(sys.executable).name, "python", "python3")
                else:
                    try:
                        rx = re.compile(f"^(?:{pat})$" if exact else pat, re.IGNORECASE)
                        if rx.search(haystack) or (not exact and rx.search(self_comm)):
                            matched = True
                    except re.error:
                        rx = None
                        if pat.lower() in haystack.lower():
                            matched = True
                if matched:
                    return (
                        f"Blocked: `{base}` pattern {pat!r} matches Anton's own agent process. "
                        "Target only your specific child script/service name (e.g. `pkill -f my_server.py`) "
                        "or kill its saved PID."
                    )
                # The launcher shell holds the task text: a script name from the task matches it.
                for anc_pid, (anc_cmd, anc_comm) in ancestor_procs.items():
                    if base == "killall":
                        anc_hit = bool(anc_comm) and pat == anc_comm
                    elif rx is None:
                        anc_hit = pat.lower() in (anc_cmd if use_full else anc_comm).lower()
                    else:
                        anc_hit = bool(rx.search(anc_cmd if use_full else anc_comm))
                    if anc_hit:
                        return (
                            f"Blocked: `{base}` pattern {pat!r} also matches the process that launched "
                            f"Anton (PID {anc_pid}: `{(anc_cmd or anc_comm)[:80]}`), whose command line "
                            "holds the task text, so it would end this run. Anchor the pattern to the "
                            "program you started, e.g. `pkill -f '^python3 /path/to/script.py'`, or "
                            "kill the PID you saved when you started it."
                        )
    return None


def _is_explicit_sleep_wait(command: str) -> bool:
    """Return True when the command explicitly polls/waits via `sleep` (bounded by bash timeout)."""
    stripped = _strip_heredoc_bodies(command)
    return bool(re.search(r"(?:^|[;&|\n])\s*(?:timeout\s+\S+\s+)?sleep\s+\d", stripped))


def _is_readonly_bash_command(command: str) -> bool:
    """Return True if a bash command appears to be pure read-only inspection (no writes/redirects)."""
    stripped = _strip_heredoc_bodies(command)
    if ">" in stripped or "<<" in command or "tee " in stripped or "tee\t" in stripped:
        return False
    segments = _split_shell_segments(stripped)
    if not segments:
        return False
    for seg in segments:
        base, args = _extract_segment_cmd_and_args(seg)
        if not base:
            continue
        if base == "sed" and any(a == "-i" or a.startswith("-i") for a in args):
            return False
        if base == "git":
            if not args or args[0] not in ("status", "diff", "log", "show", "branch", "rev-parse", "ls-files"):
                return False
            continue
        if base not in _READONLY_BINS:
            return False
    return True


def _is_pure_file_write_command(command: str) -> bool:
    """Return True if a bash command ONLY writes/copies/moves files without running any verification."""
    stripped = _strip_heredoc_bodies(command)
    segments = _split_shell_segments(stripped)
    if not segments:
        return False
    saw_write = False
    for seg in segments:
        base, args = _extract_segment_cmd_and_args(seg)
        if not base:
            continue
        if base in ("cat", "echo", "printf", "tee") and (">" in seg or base == "tee"):
            saw_write = True
            continue
        if base in ("cp", "mv", "chmod", "chown", "mkdir", "touch", "ln", "install"):
            saw_write = True
            continue
        if base == "sed" and any(a == "-i" or a.startswith("-i") for a in args):
            saw_write = True
            continue
        return False
    return saw_write


def _normalize_cmd_sig(command: str) -> str:
    return " ".join(command.strip().split())[:240]


def _output_sig(output: str) -> str:
    return hashlib.sha1(output.encode("utf-8", errors="replace")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Process-group CPU & I/O readers for 60s silence hang watchdog
# ---------------------------------------------------------------------------

def _collect_proc_descendants_and_pgrp(root_pid: int) -> tuple[set[int], dict[int, int]]:
    """Walk Linux `/proc` returning `(target_pids, pid_to_cpu_ticks)` for `pgrp==root_pid` U `descendants(root_pid)`."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return set(), {}
    try:
        entries = os.listdir("/proc")
    except OSError:
        return set(), {}

    children_by_ppid: dict[int, list[int]] = {}
    pgrp_matches: set[int] = set()
    cpu_by_pid: dict[int, int] = {}

    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        try:
            raw = Path(f"/proc/{name}/stat").read_text(encoding="ascii", errors="replace")
        except OSError:
            continue
        rparen = raw.rfind(")")
        if rparen == -1:
            continue
        fields = raw[rparen + 2 :].split()
        if len(fields) < 15:
            continue
        try:
            ppid = int(fields[1])
            proc_pgrp = int(fields[2])
            cpu = int(fields[11]) + int(fields[12]) + int(fields[13]) + int(fields[14])
        except ValueError:
            continue
        children_by_ppid.setdefault(ppid, []).append(pid)
        cpu_by_pid[pid] = cpu
        if proc_pgrp == root_pid:
            pgrp_matches.add(pid)

    targets: set[int] = set(pgrp_matches)
    if root_pid in cpu_by_pid:
        targets.add(root_pid)
    queue = list(targets)
    while queue:
        cur = queue.pop()
        for child in children_by_ppid.get(cur, ()):
            if child not in targets:
                targets.add(child)
                queue.append(child)
    return targets, cpu_by_pid


def _pgid_activity_counters(pgid: int) -> tuple[int, int, int, bool]:
    """Return `(target_cpu, target_io, other_container_cpu, found_any)` across `/proc`."""
    targets, cpu_by_pid = _collect_proc_descendants_and_pgrp(pgid)
    if not targets:
        return 0, 0, 0, False
    total_cpu = 0
    total_io = 0
    for pid in targets:
        total_cpu += cpu_by_pid.get(pid, 0)
        try:
            io_raw = Path(f"/proc/{pid}/io").read_text(encoding="ascii", errors="replace")
            for line in io_raw.splitlines():
                if line.startswith(("rchar:", "wchar:", "read_bytes:", "write_bytes:")):
                    total_io += int(line.split(":", 1)[1].strip())
        except (OSError, ValueError):
            pass
    self_pids = _self_ancestor_pids()
    other_cpu = sum(
        ticks for pid, ticks in cpu_by_pid.items()
        if pid > 1 and pid not in targets and pid not in self_pids
    )
    return total_cpu, total_io, other_cpu, True


# ---------------------------------------------------------------------------
# Persistent session bash & pacing state
# ---------------------------------------------------------------------------

@dataclass
class SweBashState:
    """Persistent working directory, pacing, loop-breaker, and fact-gate state."""

    initial_cwd: Path
    cwd: Path
    turn_started_monotonic: float | None = None
    next_elapsed_note_s: float = UNKNOWN_LIMIT_FIRST_NOTE_S
    wall_clock_50_emitted: bool = False
    wall_clock_75_emitted: bool = False
    wall_clock_90_emitted: bool = False
    # Compatibility fields
    wall_clock_70_emitted: bool = False
    wall_clock_88_emitted: bool = False
    consecutive_nonzero_exits: int = 0
    next_streak_trigger: int = NONZERO_EXIT_STREAK_TRIGGER
    streak_nudge_count: int = 0
    # Loop detection for rc==0 exact repeats, 2/3/4-step cycles, and no-progress spins
    recent_bash_sigs: deque[tuple[str, int, str]] = field(default_factory=lambda: deque(maxlen=24))
    exact_repeat_nudge_count: int = 0
    last_exact_repeat_round: int = -100
    oscillating_nudge_count: int = 0
    last_oscillating_round: int = -100
    cyclic_nudge_count: int = 0
    last_cyclic_round: int = -100
    rounds_since_progress: int = 0
    no_progress_nudge_count: int = 0
    last_no_progress_round: int = -100
    force_text_exit: bool = False
    data_download_note_emitted: bool = False
    # Working-memory checkpoints (R35/R65 under 75% clock)
    mem_checkpoints_emitted: set[int] = field(default_factory=set)
    # Fact-gate & prepare_finish trackers
    last_bash_rc: int | None = None
    last_bash_command: str = ""
    has_unverified_edit: bool = False
    unverified_edit_paths: list[str] = field(default_factory=list)
    prepare_finish_attempts: int = 0
    prepare_finish_failures: int = 0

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
        self.next_elapsed_note_s = UNKNOWN_LIMIT_FIRST_NOTE_S
        self.wall_clock_50_emitted = False
        self.wall_clock_75_emitted = False
        self.wall_clock_90_emitted = False
        self.wall_clock_70_emitted = False
        self.wall_clock_88_emitted = False
        self.consecutive_nonzero_exits = 0
        self.next_streak_trigger = NONZERO_EXIT_STREAK_TRIGGER
        self.streak_nudge_count = 0
        self.recent_bash_sigs.clear()
        self.exact_repeat_nudge_count = 0
        self.last_exact_repeat_round = -100
        self.oscillating_nudge_count = 0
        self.last_oscillating_round = -100
        self.cyclic_nudge_count = 0
        self.last_cyclic_round = -100
        self.rounds_since_progress = 0
        self.no_progress_nudge_count = 0
        self.last_no_progress_round = -100
        self.force_text_exit = False
        self.data_download_note_emitted = False
        self.mem_checkpoints_emitted.clear()
        self.last_bash_rc = None
        self.last_bash_command = ""
        self.has_unverified_edit = False
        self.unverified_edit_paths.clear()
        self.prepare_finish_attempts = 0
        self.prepare_finish_failures = 0

    def remaining_budget_seconds(self, now: float | None = None) -> float | None:
        budget_s = agent_timeout_seconds()
        if budget_s <= 0.0 or self.turn_started_monotonic is None:
            return None
        cur_now = time.monotonic() if now is None else now
        elapsed = max(0.0, cur_now - self.turn_started_monotonic)
        return max(0.0, budget_s - elapsed)

    def clamp_bash_timeout(
        self,
        requested_s: int,
        now: float | None = None,
        *,
        reserve_s: int = DYNAMIC_TIMEOUT_RESERVE_S,
    ) -> tuple[int, bool, float | None]:
        """Clamp `requested_s` against remaining wall-clock budget: `min(req, max(15, int(rem - reserve_s)))`."""
        rem = self.remaining_budget_seconds(now=now)
        if rem is None:
            return requested_s, False, None
        cap = max(DYNAMIC_TIMEOUT_FLOOR_S, int(rem - reserve_s))
        if requested_s > cap:
            return cap, True, rem
        return requested_s, False, rem

    def record_tool_outcome(self, ok: bool) -> None:
        """Non-bash tool outcome hook (does NOT reset the bash failure streak)."""
        if not ok:
            return

    def _is_tmp_scratch_path(self, path: str) -> bool:
        p = (path or "").strip()
        if not p:
            return False
        try:
            resolved = Path(p).resolve()
            ws = self.initial_cwd.resolve()
            if resolved == ws or ws in resolved.parents:
                return False
        except OSError:
            pass
        return p == "/tmp" or p.startswith("/tmp/") or p.startswith("/var/tmp/")

    def record_file_edit(self, path: str) -> None:
        if self._is_tmp_scratch_path(path):
            self.rounds_since_progress += 1
            return
        self.has_unverified_edit = True
        self.rounds_since_progress = 0
        if path and path not in self.unverified_edit_paths:
            self.unverified_edit_paths.append(path)
            if len(self.unverified_edit_paths) > 20:
                self.unverified_edit_paths = self.unverified_edit_paths[-20:]

    def record_bash_exit(self, rc: int) -> None:
        self.last_bash_rc = rc
        if rc == 0:
            self.consecutive_nonzero_exits = 0
            self.next_streak_trigger = NONZERO_EXIT_STREAK_TRIGGER
        else:
            self.consecutive_nonzero_exits += 1

    def record_bash_execution(
        self,
        command: str,
        rc: int,
        output: str,
        *,
        update_loop_history: bool = True,
    ) -> None:
        """Record a completed bash execution for loop-breakers and deterministic fact checks."""
        self.last_bash_rc = rc
        self.last_bash_command = command
        readonly = _is_readonly_bash_command(command)
        pure_write = _is_pure_file_write_command(command)
        sig = (_normalize_cmd_sig(command), rc, _output_sig(output))
        seen_before = sig in self.recent_bash_sigs

        if rc == 0:
            if not readonly:
                self.consecutive_nonzero_exits = 0
                self.next_streak_trigger = NONZERO_EXIT_STREAK_TRIGGER
            _tmp_only_write = bool(
                re.search(r"(?:>>?\s*['\"]?/tmp/|\btee\s+(?:-a\s+)?['\"]?/tmp/)", command)
                and not re.search(r"(?:>>?\s*['\"]?(?!/tmp/|/dev/null)[A-Za-z0-9_./~-])", command)
            )
            if pure_write and not _tmp_only_write:
                self.has_unverified_edit = True
                self.rounds_since_progress = 0
            elif pure_write and _tmp_only_write:
                self.rounds_since_progress += 1
            else:
                self.has_unverified_edit = False
                self.unverified_edit_paths.clear()
                if readonly or seen_before or _tmp_only_write:
                    self.rounds_since_progress += 1
                elif ">" in command or "<<" in command or any(
                    tok in command
                    for tok in (
                        "make", "gcc", "g++", "clang", "cargo", "npm", "bun", "pip", "sed -i", "patch", "cmake"
                    )
                ):
                    self.rounds_since_progress = 0
                else:
                    self.rounds_since_progress += 1
        else:
            self.consecutive_nonzero_exits += 1
            self.rounds_since_progress += 1

        if update_loop_history:
            self.recent_bash_sigs.append(sig)

    def _has_exact_repeat(self) -> bool:
        if len(self.recent_bash_sigs) < EXACT_REPEAT_TRIGGER:
            return False
        tail = list(self.recent_bash_sigs)[-EXACT_REPEAT_TRIGGER:]
        return all(item == tail[0] for item in tail[1:])

    def _has_oscillating_loop(self) -> bool:
        if len(self.recent_bash_sigs) < 4:
            return False
        a1, b1, a2, b2 = list(self.recent_bash_sigs)[-4:]
        return a1 == a2 and b1 == b2 and a1 != b1

    def _has_cyclic_loop(self) -> int:
        """Return cycle length (3 or 4) if recent bash calls form an exact 3- or 4-step cycle."""
        items = list(self.recent_bash_sigs)
        for k in (3, 4):
            if len(items) >= 2 * k:
                first = items[-2 * k : -k]
                second = items[-k:]
                if first == second and len(set(first)) >= 2:
                    return k
        return 0

    def collect_pacing_notes(
        self,
        *,
        turn_rounds: int,
        now: float | None = None,
        started_monotonic: float | None = None,
        skip_streak_nudge: bool = False,
    ) -> list[str]:
        """Return concise KV-cache-preserving pacing and loop-breaker notes for the tool-result footer."""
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
            if frac >= WALL_CLOCK_TENTH_FRACTION and not self.wall_clock_90_emitted:
                self.wall_clock_50_emitted = True
                self.wall_clock_75_emitted = True
                self.wall_clock_90_emitted = True
                self.wall_clock_70_emitted = True
                self.wall_clock_88_emitted = True
                notes.append(
                    f"[Time budget: {_format_duration(elapsed)} elapsed ({pct}% of "
                    f"{_format_duration(budget_s)} limit, ~{_format_duration(remaining)} remaining — "
                    "1/10 remaining). Wrap up now: stop exploration, long runs, or sleeps; ensure "
                    "all required deliverables exist and are valid at their final paths, run one "
                    "fast end-to-end check exiting 0, remove temporary workspace scratch files, "
                    "and reply with your final summary before timeout.]"
                )
                _log_pacing_event(
                    "wall_clock_90",
                    round=turn_rounds,
                    elapsed_s=round(elapsed, 1),
                    budget_s=round(budget_s, 1),
                )
            elif frac >= WALL_CLOCK_QUARTER_FRACTION and not self.wall_clock_75_emitted:
                self.wall_clock_50_emitted = True
                self.wall_clock_75_emitted = True
                self.wall_clock_70_emitted = True
                notes.append(
                    f"[Time budget: {_format_duration(elapsed)} elapsed ({pct}% of "
                    f"{_format_duration(budget_s)} limit, ~{_format_duration(remaining)} remaining — "
                    "1/4 remaining). Prioritize finalizing required deliverables on disk and "
                    "running full end-to-end verification over further exploration or micro-optimization.]"
                )
                _log_pacing_event(
                    "wall_clock_75",
                    round=turn_rounds,
                    elapsed_s=round(elapsed, 1),
                    budget_s=round(budget_s, 1),
                )
            elif frac >= WALL_CLOCK_HALF_FRACTION and not self.wall_clock_50_emitted:
                self.wall_clock_50_emitted = True
                notes.append(
                    f"[Time budget: {_format_duration(elapsed)} elapsed ({pct}% of "
                    f"{_format_duration(budget_s)} limit, ~{_format_duration(remaining)} remaining — "
                    "1/2 remaining). Make sure a working solution is written to the required "
                    "output path(s) soon and reserve time for thorough end-to-end verification.]"
                )
                _log_pacing_event(
                    "wall_clock_50",
                    round=turn_rounds,
                    elapsed_s=round(elapsed, 1),
                    budget_s=round(budget_s, 1),
                )

        if not skip_streak_nudge and not self.wall_clock_90_emitted:
            if (
                self.consecutive_nonzero_exits >= self.next_streak_trigger
                and self.streak_nudge_count < NONZERO_EXIT_STREAK_MAX_NUDGES
            ):
                self.streak_nudge_count += 1
                self.next_streak_trigger = self.consecutive_nonzero_exits + NONZERO_EXIT_STREAK_TRIGGER
                notes.append(
                    f"[Loop breaker: the last {self.consecutive_nonzero_exits} bash executions "
                    "exited non-zero. Stop repeating incremental tweaks: re-read the exact error "
                    "and inspect the actual workspace files and inputs to identify the root cause, "
                    "then switch strategy.]"
                )
                _log_pacing_event(
                    "nonzero_streak",
                    round=turn_rounds,
                    streak=self.consecutive_nonzero_exits,
                )
            elif (
                self._has_exact_repeat()
                and self.exact_repeat_nudge_count < EXACT_REPEAT_MAX_NUDGES
                and (turn_rounds - self.last_exact_repeat_round) >= LOOP_NUDGE_COOLDOWN_ROUNDS
            ):
                self.exact_repeat_nudge_count += 1
                self.last_exact_repeat_round = turn_rounds
                notes.append(
                    "[Loop breaker: the exact same bash command produced identical output "
                    f"{EXACT_REPEAT_TRIGGER} times in a row. Do not repeat it again — change "
                    "what you inspect, edit, or test.]"
                )
                _log_pacing_event("exact_repeat", round=turn_rounds)
            elif (
                self._has_oscillating_loop()
                and self.oscillating_nudge_count < OSCILLATING_LOOP_MAX_NUDGES
                and (turn_rounds - self.last_oscillating_round) >= LOOP_NUDGE_COOLDOWN_ROUNDS
            ):
                self.oscillating_nudge_count += 1
                self.last_oscillating_round = turn_rounds
                notes.append(
                    "[Loop breaker: detected an oscillating A-B-A-B command loop with unchanged "
                    "outputs. Step back, check your assumptions against the actual specification "
                    "and files, and take a genuinely different step.]"
                )
                _log_pacing_event("oscillating_loop", round=turn_rounds)
            else:
                cycle_k = self._has_cyclic_loop()
                if (
                    cycle_k
                    and self.cyclic_nudge_count < CYCLIC_LOOP_MAX_NUDGES
                    and (turn_rounds - self.last_cyclic_round) >= LOOP_NUDGE_COOLDOWN_ROUNDS
                ):
                    self.cyclic_nudge_count += 1
                    self.last_cyclic_round = turn_rounds
                    notes.append(
                        f"[Loop breaker: detected a repeated {cycle_k}-step command cycle with unchanged "
                        "outputs. Stop repeating this cycle, re-check the root requirement, and apply "
                        "a concrete fix or move on to final verification.]"
                    )
                    _log_pacing_event("cyclic_loop", round=turn_rounds, cycle_len=cycle_k)
                elif (
                    self.rounds_since_progress >= NO_PROGRESS_HARD_FINALIZE_TRIGGER
                    and self.no_progress_nudge_count >= NO_PROGRESS_SPIN_MAX_NUDGES
                    and not self.force_text_exit
                ):
                    self.force_text_exit = True
                    notes.append(
                        f"[FINALIZE: {self.rounds_since_progress} consecutive tool calls occurred without "
                        "any workspace file edit or build update. Tool calling is now closed; reply directly "
                        "in plain text with your concise final summary of what is verified on disk.]"
                    )
                    _log_pacing_event(
                        "spin_force_finalize",
                        round=turn_rounds,
                        spin_rounds=self.rounds_since_progress,
                    )
                elif (
                    self.rounds_since_progress >= NO_PROGRESS_SPIN_TRIGGER
                    and self.no_progress_nudge_count < NO_PROGRESS_SPIN_MAX_NUDGES
                    and (turn_rounds - self.last_no_progress_round) >= NO_PROGRESS_SPIN_COOLDOWN
                ):
                    self.no_progress_nudge_count += 1
                    self.last_no_progress_round = turn_rounds
                    notes.append(
                        f"[Loop breaker: {self.rounds_since_progress} consecutive tool calls without "
                        "saving any workspace file edit or build update. Stop spinning on repeated "
                        "checks: either apply a concrete fix to the deliverable file(s) and verify it, "
                        "or if all requirements are already verified, stop calling tools and reply "
                        "directly in plain text with your final summary.]"
                    )
                    _log_pacing_event(
                        "no_progress_spin",
                        round=turn_rounds,
                        spin_rounds=self.rounds_since_progress,
                    )

        # Not beside FINALIZE, which closes the tools this note asks the model to use.
        if budget_s <= 0.0 and not self.force_text_exit:
            elapsed = max(0.0, cur_now - self.turn_started_monotonic)
            if elapsed >= self.next_elapsed_note_s:
                while self.next_elapsed_note_s <= elapsed:
                    self.next_elapsed_note_s *= 2
                notes.append(
                    f"[Time: {_format_duration(elapsed)} elapsed, limit unknown. If a complete result is "
                    "not at the required output path(s) yet, get one there next. Let a long run that is "
                    "needed finish; do not repeat a run that completed unless its code or inputs changed. "
                    "Once a result is saved, use the time to test it on inputs other than the given example.]"
                )
                _log_pacing_event("elapsed_no_limit", round=turn_rounds, elapsed_s=round(elapsed, 1))

        # R35 / R65 working-memory checkpoints strictly under 75% wall-clock budget
        cur_frac = (
            max(0.0, cur_now - self.turn_started_monotonic) / budget_s
            if budget_s > 0.0 and self.turn_started_monotonic is not None
            else 0.0
        )
        if (
            cur_frac < MEM_CHECKPOINT_MAX_ELAPSED_FRACTION
            and not self.wall_clock_75_emitted
            and not self.wall_clock_90_emitted
        ):
            for milestone in MEM_CHECKPOINT_ROUNDS:
                if turn_rounds >= milestone and milestone not in self.mem_checkpoints_emitted:
                    self.mem_checkpoints_emitted.add(milestone)
                    notes.append(
                        f"[Working-memory checkpoint (round {turn_rounds}): pause briefly to reconcile "
                        "verified facts vs remaining failing requirements, discard dead-end hypotheses, "
                        "and focus directly on the single highest-impact blocker.]"
                    )
                    _log_pacing_event("mem_checkpoint", round=turn_rounds, milestone=milestone)
                    break

        return notes


def append_pacing_notes_to_tool_results(tool_results: list[dict], notes: list[str]) -> bool:
    """Append pacing/loop-breaker notes to the footer of the last tool_result (KV-cache-preserving)."""
    if not tool_results or not notes:
        return False
    block_text = "\n".join(notes)
    for entry in reversed(tool_results):
        if not isinstance(entry, dict) or entry.get("type") != "tool_result":
            continue
        content = entry.get("content")
        if isinstance(content, str):
            entry["content"] = f"{content}\n\n{block_text}"
            return True
        if isinstance(content, list):
            entry["content"] = [*content, {"type": "text", "text": f"\n{block_text}"}]
            return True
    return False


# ---------------------------------------------------------------------------
# Bounded ANSI/CR/dedup output hygiene (9K = 3K head + 6K tail)
# ---------------------------------------------------------------------------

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
    """Terminate and reap the subprocess, its process group, and any new-pgrp descendants."""
    pid = proc.pid
    descendants, _ = _collect_proc_descendants_and_pgrp(pid)
    if proc.poll() is None:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pid, signal.SIGTERM)
        for dpid in descendants:
            if dpid != pid:
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    os.kill(dpid, signal.SIGTERM)
        try:
            proc.wait(timeout=_TERM_GRACE_S)
        except subprocess.TimeoutExpired:
            pass
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pid, signal.SIGKILL)
    for dpid in descendants:
        if dpid != pid:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.kill(dpid, signal.SIGKILL)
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
    silence_watchdog_s: float | None = None,
) -> tuple[int, str, bool, bool, bool]:
    """Run bash in its own process group.

    Returns `(rc, output, timed_out, bg_open, watchdog_killed)`.
    """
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
    watchdog_killed = False
    start_t = time.monotonic()
    deadline = start_t + timeout_s
    exited_at: float | None = None

    wd_limit = SILENCE_WATCHDOG_S if silence_watchdog_s is None else float(silence_watchdog_s)
    wd_poll_interval = min(_WATCHDOG_POLL_INTERVAL_S, max(0.15, wd_limit / 6.0)) if wd_limit > 0 else 0.0
    wd_arm_delay = min(15.0, wd_limit / 4.0) if wd_limit > 0 else 0.0
    last_output_at = start_t
    last_activity_at = start_t
    last_wd_poll = start_t
    baseline_cpu: int | None = None
    baseline_io: int | None = None
    baseline_other_cpu: int | None = None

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
            elif rc is None and wd_limit > 0.0 and (now - last_output_at) >= wd_arm_delay:
                if (now - last_wd_poll) >= wd_poll_interval:
                    last_wd_poll = now
                    cpu_ticks, io_bytes, other_cpu, found = _pgid_activity_counters(proc.pid)
                    if found:
                        if baseline_cpu is None:
                            baseline_cpu = cpu_ticks
                            baseline_io = io_bytes
                            baseline_other_cpu = other_cpu
                        elif (
                            cpu_ticks > baseline_cpu
                            or (baseline_io is not None and io_bytes > baseline_io)
                            or (
                                baseline_other_cpu is not None
                                and (other_cpu - baseline_other_cpu) >= _OTHER_CONTAINER_CPU_ACTIVE_TICKS
                            )
                        ):
                            baseline_cpu = cpu_ticks
                            baseline_io = io_bytes
                            baseline_other_cpu = other_cpu
                            last_activity_at = now
                        elif (now - last_output_at) >= wd_limit and (now - last_activity_at) >= wd_limit:
                            watchdog_killed = True
                            _kill_process_group_sync(proc)
                            exited_at = time.monotonic()
            elif rc is not None and exited_at is None:
                exited_at = now

            if exited_at is None:
                wait_slice = min(0.1, max(0.01, deadline - now))
            else:
                remaining_drain = _POST_EXIT_DRAIN_S - (now - exited_at)
                if remaining_drain <= 0:
                    bg_open = not timed_out and not watchdog_killed and not eof_reached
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
                    now_r = time.monotonic()
                    last_output_at = now_r
                    last_activity_at = now_r
                    baseline_cpu = None
                    baseline_io = None
                    baseline_other_cpu = None
            elif exited_at is not None and eof_reached:
                break
    finally:
        with contextlib.suppress(Exception):
            proc.stdout.close()
        if proc.poll() is None:
            _kill_process_group_sync(proc)

    rc = proc.returncode if proc.returncode is not None else -1
    return rc, collector.render(), timed_out, bg_open, watchdog_killed


async def _execute_swe_bash_on_state(
    state: SweBashState,
    tc_input: dict,
    *,
    apply_dynamic_clamp: bool = True,
    max_timeout_override: int | None = None,
    record_state: bool = True,
    budget_reserve_s: int = DYNAMIC_TIMEOUT_RESERVE_S,
    update_loop_history: bool = True,
) -> tuple[int, ToolOutcome, bool]:
    """Core bash runner shared by the main solver and isolated QA sub-session."""
    command = tc_input.get("command") if isinstance(tc_input, dict) else None
    if not isinstance(command, str) or not command.strip():
        return (
            -1,
            ToolOutcome(
                content="Error: `command` must be a non-empty string.",
                ok=False,
                reason="missing_command",
            ),
            False,
        )

    tty_block = check_interactive_tty_command(command)
    if tty_block is not None:
        _log_pacing_event("interactive_tty_blocked", cmd=command.strip()[:80])
        return (
            -1,
            ToolOutcome(content=tty_block, ok=False, reason="interactive_tty_blocked"),
            False,
        )

    integrity_block = check_integrity_guard(command)
    if integrity_block is not None:
        _log_pacing_event("integrity_guard_blocked", cmd=command.strip()[:80])
        return (
            -1,
            ToolOutcome(content=integrity_block, ok=False, reason="integrity_guard_blocked"),
            False,
        )

    # Off the event loop: the guard may run a short read-only `ps | grep` producer.
    prev_cwd = state.current_cwd()
    self_kill_block = await asyncio.to_thread(check_self_kill_guard, command, cwd=prev_cwd)
    if self_kill_block is not None:
        _log_pacing_event("self_kill_blocked", cmd=command.strip()[:80])
        return (
            -1,
            ToolOutcome(content=self_kill_block, ok=False, reason="self_kill_blocked"),
            False,
        )

    requested_timeout = _clamp_timeout(tc_input.get("timeout_s"))
    if max_timeout_override is not None:
        requested_timeout = max(1, min(requested_timeout, max_timeout_override))

    was_clamped = False
    rem_budget: float | None = None
    if apply_dynamic_clamp:
        timeout_s, was_clamped, rem_budget = state.clamp_bash_timeout(
            requested_timeout, reserve_s=budget_reserve_s
        )
    else:
        timeout_s = requested_timeout

    shell = _bash_executable()

    fd, cwd_tmp = tempfile.mkstemp(prefix="anton-swe-cwd-", suffix=".txt")
    os.close(fd)
    cwd_file = Path(cwd_tmp)

    wrapped = _wrap_command_with_cwd_trap(command, cwd_file)
    cancel_event = threading.Event()

    timed_out = False
    watchdog_killed = False
    try:
        rc, output, timed_out, bg_open, watchdog_killed = await asyncio.to_thread(
            _run_bash_blocking,
            shell=shell,
            wrapped=wrapped,
            cwd=prev_cwd,
            timeout_s=timeout_s,
            cancel_event=cancel_event,
            silence_watchdog_s=0.0 if _is_explicit_sleep_wait(command) else None,
        )
    except asyncio.CancelledError:
        cancel_event.set()
        raise
    except OSError as exc:
        return (
            -1,
            ToolOutcome(
                content=f"Error: failed to start bash: {exc}",
                ok=False,
                reason="spawn_failed",
            ),
            False,
        )
    finally:
        new_cwd_str = ""
        if not timed_out and not watchdog_killed:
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

    if watchdog_killed:
        if record_state:
            state.record_bash_execution(command, -1, output, update_loop_history=update_loop_history)
        _log_pacing_event("silence_watchdog", cmd=command.strip()[:80])
        header = (
            f"exit_code: -1 (terminated by {int(SILENCE_WATCHDOG_S)}s 0-output+0-CPU hang "
            "watchdog; process group killed — check for stdin waits, deadlocks, or long blind sleeps)"
        )
        return -1, ToolOutcome(content=f"{header}\n{output}", ok=False, reason="silence_watchdog"), True

    if timed_out:
        if record_state:
            state.record_bash_execution(command, -1, output, update_loop_history=update_loop_history)
        clamp_note = (
            f" [clamped from {requested_timeout}s due to ~{_format_duration(rem_budget or 0.0)} remaining]"
            if was_clamped
            else ""
        )
        header = f"exit_code: -1 (timed out after {timeout_s}s{clamp_note}; process group terminated)"
        return -1, ToolOutcome(content=f"{header}\n{output}", ok=False, reason="timeout"), True

    if record_state:
        state.record_bash_execution(command, rc, output, update_loop_history=update_loop_history)
    header = f"exit_code: {rc}"
    if cwd_changed:
        header += f" | cwd: {state.cwd}"
    if bg_open:
        output += (
            "\n[note: a background process kept stdout/stderr open; redirect stdio "
            "(e.g. >/tmp/out.log 2>&1 </dev/null &) when launching daemons]"
        )
    if record_state and rc == 0 and not state.data_download_note_emitted and _fetches_dataset(command):
        state.data_download_note_emitted = True
        _log_pacing_event("data_download_note", cmd=command.strip()[:80])
        output += SWE_DATA_DOWNLOAD_NOTE

    return rc, ToolOutcome(content=f"{header}\n{output}", ok=True), False


async def handle_swe_bash(session: "ChatSession", tc_input: dict) -> ToolOutcome:
    """Execute a bash command with persistent cwd, guards, dynamic timeout clamping, and 9K hygiene."""
    state = _get_or_create_swe_state(session)
    _, outcome, _ = await _execute_swe_bash_on_state(
        state,
        tc_input,
        apply_dynamic_clamp=True,
        record_state=True,
    )
    return outcome


async def run_swe_bash_isolated(
    state: SweBashState,
    tc_input: dict,
    *,
    max_timeout_s: int = QA_BASH_MAX_TIMEOUT_S,
) -> tuple[int, str, bool]:
    """Run one bash command on an isolated `SweBashState` for the blind QA sub-session."""
    rc, outcome, timed_out = await _execute_swe_bash_on_state(
        state,
        tc_input,
        apply_dynamic_clamp=False,
        max_timeout_override=max_timeout_s,
        record_state=False,
    )
    content = outcome.content if isinstance(outcome.content, str) else str(outcome.content)
    return rc, content, timed_out


SWE_BASH_TOOL = ToolDef(
    name="bash",
    description=(
        "Execute a non-interactive bash command in the container environment with the real PATH. "
        "The working directory persists across calls (`cd` updates it); shell variables and exports "
        "do not persist between separate calls. Batch related commands when practical and keep "
        "stdout concise (output is ANSI/CR-cleaned and head+tail truncated at ~9K chars; timeout "
        "clamps to remaining wall-clock budget)."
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


async def handle_swe_prepare_finish(session: "ChatSession", tc_input: dict) -> ToolOutcome:
    """Run deterministic fact checks, optional final verify_command, and blind QA."""
    t0 = time.monotonic()
    state = _get_or_create_swe_state(session)
    turn_rounds = getattr(session, "_turn_tool_rounds", 0)
    state.prepare_finish_attempts += 1

    if not isinstance(tc_input, dict):
        state.prepare_finish_failures += 1
        log_prepare_finish_event(
            status="failed_invalid",
            saved_llm_call=False,
            verify_rc=None,
            has_verify_cmd=False,
            duration_s=round(time.monotonic() - t0, 3),
            attempt=state.prepare_finish_attempts,
            round=turn_rounds,
        )
        return ToolOutcome(
            content="Error: invalid arguments for `prepare_finish`.",
            ok=False,
            reason="invalid_args",
        )

    summary = tc_input.get("summary")
    raw_verify = tc_input.get("verify_command", "")
    if not isinstance(summary, str) or not summary.strip():
        state.prepare_finish_failures += 1
        log_prepare_finish_event(
            status="failed_invalid",
            saved_llm_call=False,
            verify_rc=None,
            has_verify_cmd=bool(isinstance(raw_verify, str) and raw_verify.strip()),
            duration_s=round(time.monotonic() - t0, 3),
            attempt=state.prepare_finish_attempts,
            round=turn_rounds,
        )
        return ToolOutcome(
            content="Error: `summary` must be a non-empty string.",
            ok=False,
            reason="invalid_args",
        )
    if raw_verify is None:
        verify_cmd = ""
    elif isinstance(raw_verify, str):
        verify_cmd = raw_verify.strip()
    else:
        state.prepare_finish_failures += 1
        log_prepare_finish_event(
            status="failed_invalid",
            saved_llm_call=False,
            verify_rc=None,
            has_verify_cmd=False,
            duration_s=round(time.monotonic() - t0, 3),
            attempt=state.prepare_finish_attempts,
            round=turn_rounds,
        )
        return ToolOutcome(
            content="Error: `verify_command` must be a string when provided.",
            ok=False,
            reason="invalid_args",
        )

    has_verify = bool(verify_cmd)
    task_prompt = ""
    if hasattr(session, "_extract_swe_original_task_prompt"):
        task_prompt = session._extract_swe_original_task_prompt(getattr(session, "_history", []))
    if not task_prompt:
        task_prompt = getattr(session, "_swe_original_task_prompt", "") or ""

    guard = None
    if hasattr(session, "_ensure_swe_workspace_guard"):
        guard = await session._ensure_swe_workspace_guard(task_prompt)
    diff_info = (
        await asyncio.to_thread(guard.diff_vs_base)
        if guard is not None
        else {"has_changes": False, "modified_paths": [], "summary_text": ""}
    )

    # 1. Deterministic zero-token fact checks (with 0-byte manifest exemption).
    pre_issues = await asyncio.to_thread(
        run_swe_fact_gate,
        instruction=task_prompt,
        workspace=state.initial_cwd,
        state=state,
        modified_paths=list(diff_info.get("modified_paths") or []),
        require_verified_bash=not has_verify,
    )
    if pre_issues:
        state.prepare_finish_failures += 1
        log_prepare_finish_event(
            status="failed_fact_check",
            saved_llm_call=False,
            verify_rc=None,
            has_verify_cmd=has_verify,
            duration_s=round(time.monotonic() - t0, 3),
            attempt=state.prepare_finish_attempts,
            round=turn_rounds,
            fact_failures=len(pre_issues),
        )
        bullets = "\n".join(f"- {item}" for item in pre_issues[:10])
        return ToolOutcome(
            content=(
                "prepare_finish FAILED (deterministic pre-check):\n"
                f"{bullets}\n"
                "Fix the issue(s) above and call `prepare_finish` again."
            ),
            ok=False,
            reason="fact_check_failed",
        )

    # 2. Optional final verify_command in persistent bash cwd with budget-clamped timeout.
    verify_rc: int | None = 0 if not has_verify else None
    verify_output = ""
    if has_verify:
        rc, outcome, timed_out = await _execute_swe_bash_on_state(
            state,
            {"command": verify_cmd, "timeout_s": DEFAULT_VERIFY_TIMEOUT_S},
            apply_dynamic_clamp=True,
            record_state=True,
            budget_reserve_s=VERIFY_BUDGET_RESERVE_S,
            update_loop_history=False,
        )
        verify_rc = rc
        verify_output = outcome.content if isinstance(outcome.content, str) else ""
        if not outcome.ok or rc != 0 or timed_out:
            state.prepare_finish_failures += 1
            status_label = (
                "failed_timeout"
                if outcome.reason in ("timeout", "silence_watchdog") or timed_out
                else "failed_verify"
            )
            log_prepare_finish_event(
                status=status_label,
                saved_llm_call=False,
                verify_rc=rc,
                has_verify_cmd=True,
                duration_s=round(time.monotonic() - t0, 3),
                attempt=state.prepare_finish_attempts,
                round=turn_rounds,
                fact_failures=0,
            )
            return ToolOutcome(
                content=(
                    f"prepare_finish FAILED (`verify_command` exited {rc}):\n"
                    f"{verify_output}\n"
                    "Diagnose and fix the failure, then call `prepare_finish` again."
                ),
                ok=False,
                reason=outcome.reason or "verify_failed",
            )

        # Refresh workspace diff after verify_command and verify post-state cleanly.
        if guard is not None:
            diff_info = await asyncio.to_thread(guard.diff_vs_base)
        post_issues = await asyncio.to_thread(
            run_swe_fact_gate,
            instruction=task_prompt,
            workspace=state.initial_cwd,
            state=state,
            modified_paths=list(diff_info.get("modified_paths") or []),
            require_verified_bash=False,
        )
        if post_issues:
            state.prepare_finish_failures += 1
            log_prepare_finish_event(
                status="failed_post_fact_check",
                saved_llm_call=False,
                verify_rc=rc,
                has_verify_cmd=True,
                duration_s=round(time.monotonic() - t0, 3),
                attempt=state.prepare_finish_attempts,
                round=turn_rounds,
                fact_failures=len(post_issues),
            )
            bullets = "\n".join(f"- {item}" for item in post_issues[:10])
            return ToolOutcome(
                content=(
                    "prepare_finish FAILED (post-verify check):\n"
                    f"{bullets}\n"
                    "Fix the issue(s) above and call `prepare_finish` again."
                ),
                ok=False,
                reason="fact_check_failed",
            )

    # 3. Execution-grounded blind QA breaker (when eligible).
    if hasattr(session, "_run_swe_qa_breaker"):
        budget_s = agent_timeout_seconds()
        started = getattr(state, "turn_started_monotonic", None)
        if started is None:
            started = getattr(session, "_turn_started_monotonic", None)
        elapsed_s = max(0.0, time.monotonic() - started) if started is not None else None
        qa_wakeup = await session._run_swe_qa_breaker(
            turn_rounds=turn_rounds,
            diff_info=diff_info,
            elapsed_s=elapsed_s,
            budget_s=budget_s,
            via="prepare_finish",
        )
        if qa_wakeup:
            state.prepare_finish_failures += 1
            log_prepare_finish_event(
                status="failed_qa",
                saved_llm_call=False,
                verify_rc=verify_rc,
                has_verify_cmd=has_verify,
                duration_s=round(time.monotonic() - t0, 3),
                attempt=state.prepare_finish_attempts,
                round=turn_rounds,
                fact_failures=0,
                qa_woke=True,
            )
            return ToolOutcome(
                content=(
                    "prepare_finish FAILED (independent blind QA caught a concrete defect):\n"
                    f"{qa_wakeup}\n\n"
                    "Fix the defect in the workspace, re-verify, and call `prepare_finish` again."
                ),
                ok=False,
                reason="qa_failed",
            )

    # 4. Passed! Arm immediate turn short-circuit in session.py (0 extra solver LLM calls).
    clean_summary = summary.strip()
    if has_verify:
        final_reply = f"{clean_summary}\n\n[Verified via prepare_finish: exit_code=0]"
    else:
        final_reply = f"{clean_summary}\n\n[Verified via prepare_finish]"

    with contextlib.suppress(AttributeError):
        session._swe_prepare_finish_summary = final_reply

    log_prepare_finish_event(
        status="passed",
        saved_llm_call=True,
        verify_rc=0 if has_verify else (state.last_bash_rc if state.last_bash_rc is not None else 0),
        has_verify_cmd=has_verify,
        duration_s=round(time.monotonic() - t0, 3),
        attempt=state.prepare_finish_attempts,
        round=turn_rounds,
        fact_failures=0,
        qa_woke=False,
    )
    tool_msg = "prepare_finish PASSED (all checks passed; finishing turn)."
    if verify_output:
        tool_msg = f"{tool_msg}\n{truncate_head_tail(verify_output, head_chars=800, tail_chars=1_200)}"
    return ToolOutcome(content=tool_msg, ok=True)


SWE_PREPARE_FINISH_TOOL = ToolDef(
    name="prepare_finish",
    description=(
        "Run deterministic deliverable/syntax checks and your optional final `verify_command` "
        "(in the persistent `bash` cwd), then immediately finish the turn with `summary` if "
        "everything passes (avoiding an extra model turn). If any check fails or `verify_command` "
        "exits non-zero, returns the exact failure output so you can fix it and retry."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "verify_command": {
                "type": "string",
                "description": (
                    "Optional final end-to-end shell verification command for deliverables on disk "
                    "(executed in current bash cwd with budget-clamped timeout). Check the exact "
                    "strings the instruction gives (commands, names, flags, formats), copied from "
                    "the instruction, not your own restatement of them."
                ),
            },
            "summary": {
                "type": "string",
                "description": "Concise final summary returned directly to the user if all checks pass.",
            },
        },
        "required": ["summary"],
    },
    handler=handle_swe_prepare_finish,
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


# ---------------------------------------------------------------------------
# Surgical exact-match edit_file
# ---------------------------------------------------------------------------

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
    orig_line_nums = [text.count("\n", 0, p) + 1 for p in positions]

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
        if len(orig_line_nums) > 10:
            shown_lines += f", ... (+{len(orig_line_nums) - 10} more)"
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
        state.record_file_edit(str(target))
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


# ---------------------------------------------------------------------------
# Workspace snapshot guard (/tmp/.anton_qa_base & /tmp/.anton_qa_snap)
# ---------------------------------------------------------------------------

def _hash_file_streaming(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _extract_external_targets(instruction: str, workspace: Path) -> tuple[list[Path], list[Path]]:
    """Parse explicit non-system absolute paths outside `workspace` from `instruction`."""
    ws_str = str(workspace)
    ext_dirs: list[Path] = []
    ext_files: list[Path] = []
    seen_dirs: set[str] = set()
    seen_files: set[str] = set()

    for m in _ABS_PATH_RE.finditer(instruction or ""):
        raw = m.group(1).rstrip(".,:;)")
        if not raw or raw == "/":
            continue
        norm = os.path.normpath(raw)
        if norm == "/" or norm == ws_str or norm.startswith(ws_str + "/"):
            continue
        parts = Path(norm).parts
        if len(parts) < 2:
            continue
        top = parts[1]
        if top in _QA_SYSTEM_SKIP_TOP:
            continue
        if top in ("home", "root"):
            if len(parts) >= 3 and norm not in seen_files and len(ext_files) < 12:
                seen_files.add(norm)
                ext_files.append(Path(norm))
            continue
        top_dir = Path("/") / top
        top_str = str(top_dir)
        if top_str == ws_str or ws_str.startswith(top_str + "/"):
            continue
        if top_str not in seen_dirs and len(ext_dirs) < _QA_MAX_EXT_ROOTS:
            seen_dirs.add(top_str)
            ext_dirs.append(top_dir)

    return ext_dirs, ext_files


def _remove_fs_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def _ensure_parent_dirs(root: Path, target: Path) -> None:
    rel_parts = target.relative_to(root).parts[:-1]
    cur = root
    for part in rel_parts:
        cur = cur / part
        if cur.is_symlink() or (cur.exists() and not cur.is_dir()):
            cur.unlink()
        cur.mkdir(exist_ok=True)


class SweWorkspaceGuard:
    """Pure-stdlib content-addressed workspace tracker & QA snapshot protector.

    - `capture_base()`: records a fast startup manifest under `/tmp/.anton_qa_base`.
    - `diff_vs_base()`: returns modified/added/deleted file lists & compact diff summary.
    - `capture_candidate()`: snapshots workspace files (<=10MB, modified files first) under
      `/tmp/.anton_qa_snap` before QA runs.
    - `restore_candidate()`: unconditionally reverts any workspace mutations made by QA.
    """

    def __init__(
        self,
        workspace: Path | str | None = None,
        instruction: str = "",
        base_dir: Path | str = QA_BASE_DIR,
        snap_dir: Path | str = QA_SNAP_DIR,
    ) -> None:
        self.workspace = Path(workspace if workspace is not None else os.getcwd()).resolve()
        self.base_parent = Path(base_dir).resolve()
        self.snap_parent = Path(snap_dir).resolve()
        self.run_id = f"run_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        self.base_root = self.base_parent / self.run_id
        self.snap_root = self.snap_parent / self.run_id
        self.snap_blobs = self.snap_root / "blobs"
        self.ext_dirs, self.ext_files = _extract_external_targets(instruction, self.workspace)

        self.enabled = True
        self.disabled_reason = ""
        ws_str = str(self.workspace)
        for forbidden in (str(self.base_parent), str(self.snap_parent)):
            if ws_str == "/" or ws_str == forbidden or ws_str.startswith(forbidden + "/"):
                self.enabled = False
                self.disabled_reason = f"Unsafe workspace root: {ws_str}"
                break

        self._base_manifest: dict[str, Any] | None = None
        self._candidate_manifest: dict[str, Any] | None = None
        self._stored_bytes = 0
        self._cleaned = False

    def _store_blob(self, data: bytes, digest: str) -> bool:
        blob_path = self.snap_blobs / digest
        if blob_path.exists():
            return True
        if len(data) > _QA_MAX_BLOB_FILE_BYTES:
            return False
        if self._stored_bytes + len(data) > _QA_MAX_STORE_BYTES:
            return False
        tmp_path = self.snap_blobs / f".{digest}.{uuid.uuid4().hex[:6]}.tmp"
        try:
            tmp_path.write_bytes(data)
            os.replace(tmp_path, blob_path)
            self._stored_bytes += len(data)
            return True
        except OSError:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            return False

    def _read_blob(self, digest: str | None) -> bytes | None:
        if not digest:
            return None
        try:
            return (self.snap_blobs / digest).read_bytes()
        except OSError:
            return None

    def _scan_dir(
        self,
        root: Path,
        key_prefix: str,
        max_files: int,
        hash_budget: list[int],
        max_hash_size: int,
        files_out: dict[str, dict[str, Any]],
        dirs_out: list[str],
    ) -> bool:
        truncated = False
        if not root.exists() or not root.is_dir():
            return False
        root_str = str(root)
        count = 0
        for dirpath, dirnames, filenames in os.walk(root_str, topdown=True, followlinks=False):
            rel_dir_path = Path(dirpath).relative_to(root)
            rel_dir = "" if str(rel_dir_path) == "." else rel_dir_path.as_posix()

            kept_dirs: list[str] = []
            for d in sorted(dirnames):
                if d in _QA_SKIP_DIRS:
                    continue
                full_d = Path(dirpath) / d
                rel_d = f"{rel_dir}/{d}" if rel_dir else d
                key_d = f"{key_prefix}{rel_d}"
                if full_d.is_symlink():
                    if count >= max_files:
                        truncated = True
                        break
                    try:
                        target = os.readlink(full_d)
                        files_out[key_d] = {
                            "abs_path": str(full_d),
                            "root": root_str,
                            "is_symlink": True,
                            "link_target": target,
                            "size": 0,
                            "mtime_ns": 0,
                            "atime_ns": 0,
                            "mode": 0o777,
                            "sha256": None,
                            "stored": False,
                        }
                        count += 1
                    except OSError:
                        pass
                else:
                    kept_dirs.append(d)
                    dirs_out.append(key_d)
            dirnames[:] = kept_dirs
            if truncated:
                break

            for fn in sorted(filenames):
                if count >= max_files:
                    truncated = True
                    break
                full_f = Path(dirpath) / fn
                rel_f = f"{rel_dir}/{fn}" if rel_dir else fn
                key_f = f"{key_prefix}{rel_f}"
                try:
                    st = os.lstat(full_f)
                except OSError:
                    continue

                if stat.S_ISLNK(st.st_mode):
                    try:
                        target = os.readlink(full_f)
                    except OSError:
                        continue
                    files_out[key_f] = {
                        "abs_path": str(full_f),
                        "root": root_str,
                        "is_symlink": True,
                        "link_target": target,
                        "size": 0,
                        "mtime_ns": st.st_mtime_ns,
                        "atime_ns": st.st_atime_ns,
                        "mode": stat.S_IMODE(st.st_mode),
                        "sha256": None,
                        "stored": False,
                    }
                    count += 1
                    continue

                if not stat.S_ISREG(st.st_mode):
                    continue

                size = st.st_size
                mode = stat.S_IMODE(st.st_mode)
                digest: str | None = None
                if size <= max_hash_size and hash_budget[0] >= size:
                    try:
                        digest = _hash_file_streaming(full_f)
                        hash_budget[0] -= size
                    except OSError:
                        continue

                files_out[key_f] = {
                    "abs_path": str(full_f),
                    "root": root_str,
                    "is_symlink": False,
                    "link_target": None,
                    "size": size,
                    "mtime_ns": st.st_mtime_ns,
                    "atime_ns": st.st_atime_ns,
                    "mode": mode,
                    "sha256": digest,
                    "stored": False,
                }
                count += 1

            if truncated:
                break
        return truncated

    def _capture_manifest(self, *, max_hash_size: int, total_hash_budget: int) -> dict[str, Any]:
        files: dict[str, dict[str, Any]] = {}
        dirs: list[str] = []
        hash_budget = [total_hash_budget]
        truncated_any = self._scan_dir(
            self.workspace, "", _QA_MAX_WALK_FILES, hash_budget, max_hash_size, files, dirs
        )
        for ext_dir in self.ext_dirs:
            prefix = f"@ext:{str(ext_dir).rstrip('/')}/"
            tr = self._scan_dir(
                ext_dir, prefix, _QA_MAX_EXT_ROOT_FILES, hash_budget, max_hash_size, files, dirs
            )
            truncated_any = truncated_any or tr

        for ext_f in self.ext_files:
            if not ext_f.exists() and not ext_f.is_symlink():
                continue
            try:
                st = os.lstat(ext_f)
            except OSError:
                continue
            key_f = f"@extfile:{ext_f}"
            if stat.S_ISLNK(st.st_mode):
                try:
                    target = os.readlink(ext_f)
                except OSError:
                    continue
                files[key_f] = {
                    "abs_path": str(ext_f),
                    "root": str(ext_f.parent),
                    "is_symlink": True,
                    "link_target": target,
                    "size": 0,
                    "mtime_ns": st.st_mtime_ns,
                    "atime_ns": st.st_atime_ns,
                    "mode": stat.S_IMODE(st.st_mode),
                    "sha256": None,
                    "stored": False,
                }
            elif stat.S_ISREG(st.st_mode):
                size = st.st_size
                mode = stat.S_IMODE(st.st_mode)
                digest: str | None = None
                if size <= max_hash_size and hash_budget[0] >= size:
                    try:
                        digest = _hash_file_streaming(ext_f)
                        hash_budget[0] -= size
                    except OSError:
                        continue
                files[key_f] = {
                    "abs_path": str(ext_f),
                    "root": str(ext_f.parent),
                    "is_symlink": False,
                    "link_target": None,
                    "size": size,
                    "mtime_ns": st.st_mtime_ns,
                    "atime_ns": st.st_atime_ns,
                    "mode": mode,
                    "sha256": digest,
                    "stored": False,
                }

        return {
            "created_at": time.time(),
            "truncated": truncated_any,
            "file_count": len(files),
            "dirs": dirs,
            "files": files,
        }

    def capture_base(self) -> dict[str, Any]:
        """Record fast startup manifest under `/tmp/.anton_qa_base`."""
        t0 = time.monotonic()
        if not self.enabled:
            return {"enabled": False, "reason": self.disabled_reason, "files": 0, "ms": 0}
        try:
            self.base_root.mkdir(parents=True, exist_ok=True)
            manifest = self._capture_manifest(
                max_hash_size=_QA_BASE_HASH_FILE_BYTES,
                total_hash_budget=_QA_BASE_HASH_TOTAL_BYTES,
            )
            self._base_manifest = manifest
            (self.base_root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            ms = int(round((time.monotonic() - t0) * 1000))
            return {"enabled": True, "files": manifest["file_count"], "ms": ms}
        except OSError as exc:
            self.enabled = False
            self.disabled_reason = f"Failed to capture startup manifest: {exc}"
            return {"enabled": False, "reason": self.disabled_reason, "files": 0, "ms": 0}

    @staticmethod
    def _entries_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
        if bool(a.get("is_symlink")) != bool(b.get("is_symlink")):
            return False
        if a.get("is_symlink"):
            return a.get("link_target") == b.get("link_target")
        if a.get("sha256") and b.get("sha256"):
            return a["sha256"] == b["sha256"]
        return a.get("size") == b.get("size") and a.get("mtime_ns") == b.get("mtime_ns")

    @staticmethod
    def _display_path(key: str, ent: dict[str, Any]) -> str:
        if key.startswith("@ext:") or key.startswith("@extfile:"):
            return str(ent.get("abs_path") or key)
        return key

    def _git_diff_snippet(self, max_chars: int) -> str:
        if max_chars < 200 or not (self.workspace / ".git").exists():
            return ""
        try:
            res = subprocess.run(
                ["git", "diff", "--stat", "--no-color"],
                cwd=str(self.workspace),
                capture_output=True,
                text=True,
                timeout=3,
            )
            if res.returncode != 0 or not res.stdout.strip():
                return ""
            out = res.stdout.strip()
            if len(out) > max_chars:
                out = out[: max_chars - 24] + "\n... [git diff truncated]"
            return out
        except Exception:
            return ""

    def diff_vs_base(self, *, max_listed: int = 60, max_chars: int = QA_MAX_DIFF_CHARS) -> dict[str, Any]:
        """Compare current workspace against startup manifest and return paths + <=4K summary."""
        if not self.enabled or self._base_manifest is None:
            return {
                "has_changes": False,
                "modified": [],
                "added": [],
                "deleted": [],
                "modified_paths": [],
                "total_changed": 0,
                "summary_text": "(Workspace tracking unavailable)",
            }
        cur = self._capture_manifest(
            max_hash_size=_QA_BASE_HASH_FILE_BYTES,
            total_hash_budget=_QA_BASE_HASH_TOTAL_BYTES,
        )
        base_files = self._base_manifest["files"]
        cur_files = cur["files"]
        all_keys = sorted(set(base_files.keys()) | set(cur_files.keys()))

        modified: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        added: list[tuple[str, dict[str, Any]]] = []
        deleted: list[tuple[str, dict[str, Any]]] = []

        for key in all_keys:
            in_b = key in base_files
            in_c = key in cur_files
            if in_b and not in_c:
                deleted.append((key, base_files[key]))
            elif in_c and not in_b:
                added.append((key, cur_files[key]))
            elif not self._entries_equal(base_files[key], cur_files[key]):
                modified.append((key, base_files[key], cur_files[key]))

        total_changed = len(modified) + len(added) + len(deleted)
        added_primary = [
            item for item in added
            if Path(self._display_path(item[0], item[1])).suffix.lower() not in _QA_BUILD_NOISE_SUFFIXES
        ]
        added_noise = [
            item for item in added
            if Path(self._display_path(item[0], item[1])).suffix.lower() in _QA_BUILD_NOISE_SUFFIXES
        ]

        lines: list[str] = [
            f"Changed files vs startup: {len(modified)} modified, {len(added)} added, {len(deleted)} deleted"
        ]
        listed = 0
        for key, b_ent, c_ent in modified:
            if listed >= max_listed:
                break
            disp = self._display_path(key, c_ent)
            if b_ent["is_symlink"] or c_ent["is_symlink"]:
                lines.append(f"  M {disp} (symlink -> {c_ent.get('link_target')})")
            else:
                lines.append(f"  M {disp} ({b_ent['size']} -> {c_ent['size']} bytes)")
            listed += 1
        for key, c_ent in added_primary + added_noise:
            if listed >= max_listed:
                break
            disp = self._display_path(key, c_ent)
            if c_ent["is_symlink"]:
                lines.append(f"  A {disp} (symlink -> {c_ent.get('link_target')})")
            else:
                lines.append(f"  A {disp} ({c_ent['size']} bytes)")
            listed += 1
        for key, b_ent in deleted:
            if listed >= max_listed:
                break
            disp = self._display_path(key, b_ent)
            lines.append(f"  D {disp} (was {b_ent['size']} bytes)")
            listed += 1
        if total_changed > listed:
            lines.append(f"  ... ({total_changed - listed} additional files omitted)")

        summary_text = "\n".join(lines)
        rem_chars = max_chars - len(summary_text) - 40
        git_stat = self._git_diff_snippet(rem_chars)
        if git_stat:
            summary_text += f"\n\nGit diff --stat:\n{git_stat}"
        if len(summary_text) > max_chars:
            summary_text = summary_text[: max_chars - 28] + "\n... [diff summary truncated]"

        modified_paths = [
            Path(c_ent["abs_path"])
            for _, _, c_ent in modified
            if not c_ent.get("is_symlink")
        ] + [
            Path(c_ent["abs_path"])
            for _, c_ent in added_primary
            if not c_ent.get("is_symlink")
        ]

        return {
            "has_changes": total_changed > 0,
            "modified": [self._display_path(k, c) for k, _, c in modified],
            "added": [self._display_path(k, c) for k, c in added],
            "deleted": [self._display_path(k, b) for k, b in deleted],
            "modified_paths": modified_paths,
            "total_changed": total_changed,
            "summary_text": summary_text,
        }

    def capture_candidate(self) -> dict[str, Any]:
        """Snapshot candidate workspace files (<=10MB, changed files first) under `/tmp/.anton_qa_snap`."""
        t0 = time.monotonic()
        if not self.enabled:
            return {"ok": False, "reason": self.disabled_reason}
        self.cleanup_candidate()
        self._stored_bytes = 0
        try:
            self.snap_blobs.mkdir(parents=True, exist_ok=True)
            manifest = self._capture_manifest(max_hash_size=0, total_hash_budget=0)
            base_files = (self._base_manifest or {}).get("files", {})
            cur_files = manifest["files"]

            # Priority 1: changed/added files vs startup so deliverables are ALWAYS backed up first.
            priority_keys: list[str] = []
            other_keys: list[str] = []
            for key, ent in sorted(cur_files.items()):
                if ent["is_symlink"]:
                    continue
                b_ent = base_files.get(key)
                if b_ent is None or not self._entries_equal(b_ent, ent):
                    priority_keys.append(key)
                else:
                    other_keys.append(key)

            stored_count = 0
            for key in priority_keys + other_keys:
                ent = cur_files[key]
                size = ent["size"]
                if size > _QA_MAX_BLOB_FILE_BYTES:
                    continue
                if self._stored_bytes + size > _QA_MAX_STORE_BYTES:
                    continue
                fpath = Path(ent["abs_path"])
                try:
                    data = fpath.read_bytes()
                except OSError:
                    continue
                digest = hashlib.sha256(data).hexdigest()
                ent["sha256"] = digest
                if self._store_blob(data, digest):
                    ent["stored"] = True
                    stored_count += 1

            manifest["stored_count"] = stored_count
            self._candidate_manifest = manifest
            (self.snap_root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            ms = int(round((time.monotonic() - t0) * 1000))
            return {
                "ok": True,
                "files": manifest["file_count"],
                "stored": stored_count,
                "bytes": self._stored_bytes,
                "ms": ms,
            }
        except OSError as exc:
            self.cleanup_candidate()
            return {"ok": False, "reason": f"Candidate snapshot failed: {exc}"}

    def candidate_fingerprint(self) -> str:
        """Identify the content of the captured candidate, to tell whether anything changed since."""
        files = (self._candidate_manifest or {}).get("files", {})
        parts = [
            (key, ent.get("link_target"), ent.get("sha256") or (ent["size"], ent["mtime_ns"]))
            for key, ent in sorted(files.items())
        ]
        return hashlib.sha256(repr(parts).encode("utf-8", "surrogatepass")).hexdigest()

    def restore_candidate(self) -> dict[str, Any]:
        """Unconditionally restore any workspace files modified, deleted, or created during QA."""
        result: dict[str, Any] = {
            "ok": True,
            "restored_files": 0,
            "removed_files": 0,
            "removed_dirs": 0,
            "errors": [],
        }
        if not self.enabled or self._candidate_manifest is None:
            return result

        target = self._candidate_manifest
        cur = self._capture_manifest(
            max_hash_size=_QA_MAX_BLOB_FILE_BYTES,
            total_hash_budget=_QA_MAX_STORE_BYTES,
        )
        target_files = target["files"]
        cur_files = cur["files"]
        target_dirs = set(target.get("dirs") or [])

        # 1. Restore modified or deleted files/symlinks
        for key in sorted(target_files.keys()):
            t_ent = target_files[key]
            c_ent = cur_files.get(key)
            dest = Path(t_ent["abs_path"])
            root = Path(t_ent["root"])

            if t_ent["is_symlink"]:
                if c_ent and c_ent["is_symlink"] and c_ent["link_target"] == t_ent["link_target"]:
                    continue
                try:
                    if root.exists():
                        _ensure_parent_dirs(root, dest)
                    else:
                        dest.parent.mkdir(parents=True, exist_ok=True)
                    if dest.exists() or dest.is_symlink():
                        _remove_fs_path(dest)
                    os.symlink(t_ent["link_target"], dest)
                    result["restored_files"] += 1
                except OSError as exc:
                    result["errors"].append(f"{dest}: {exc}")
                continue

            if not t_ent.get("stored"):
                if c_ent is None or (c_ent["size"], c_ent["mtime_ns"]) != (t_ent["size"], t_ent["mtime_ns"]):
                    result["errors"].append(f"{dest}: changed during QA and has no snapshot")
                continue

            same_content = (
                c_ent is not None
                and not c_ent["is_symlink"]
                and c_ent.get("size") == t_ent.get("size")
                and c_ent.get("mode") == t_ent.get("mode")
                and (
                    (c_ent.get("sha256") and c_ent.get("sha256") == t_ent.get("sha256"))
                    or (
                        c_ent.get("sha256") is None
                        and c_ent.get("mtime_ns") == t_ent.get("mtime_ns")
                    )
                )
            )
            if same_content:
                continue

            data = self._read_blob(t_ent.get("sha256"))
            if data is None:
                result["errors"].append(f"{dest}: missing snapshot blob")
                continue

            try:
                if root.exists():
                    _ensure_parent_dirs(root, dest)
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.is_symlink() or (dest.exists() and dest.is_dir()):
                    _remove_fs_path(dest)
                dest.write_bytes(data)
                os.chmod(dest, t_ent["mode"])
                if t_ent.get("atime_ns") and t_ent.get("mtime_ns"):
                    with contextlib.suppress(OSError):
                        os.utime(dest, ns=(t_ent["atime_ns"], t_ent["mtime_ns"]))
                result["restored_files"] += 1
            except OSError as exc:
                result["errors"].append(f"{dest}: {exc}")

        # 2. Recreate any directories deleted or replaced during QA
        for key_d in sorted(target_dirs, key=lambda d: d.count("/")):
            if key_d.startswith("@ext:"):
                dpath = Path(key_d[len("@ext:"):])
                root = Path("/") / dpath.parts[1]
            else:
                dpath = self.workspace / key_d
                root = self.workspace
            if dpath.is_symlink() or (dpath.exists() and not dpath.is_dir()):
                try:
                    dpath.unlink()
                except OSError as exc:
                    result["errors"].append(f"unlink {dpath}: {exc}")
                    continue
            if not dpath.exists():
                try:
                    if root.exists():
                        _ensure_parent_dirs(root, dpath)
                    dpath.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    result["errors"].append(f"mkdir {dpath}: {exc}")

        # 3. Remove any files/symlinks/empty dirs newly created inside tracked roots during QA
        if not target.get("truncated"):
            for key in sorted(cur_files.keys(), reverse=True):
                if key in target_files or key in target_dirs:
                    continue
                dest = Path(cur_files[key]["abs_path"])
                try:
                    if dest.is_symlink() or dest.is_file():
                        dest.unlink()
                        result["removed_files"] += 1
                except OSError as exc:
                    result["errors"].append(f"remove {dest}: {exc}")

            cur_dirs = sorted(cur.get("dirs") or [], key=lambda d: d.count("/"), reverse=True)
            for key_d in cur_dirs:
                if key_d in target_dirs:
                    continue
                dpath = Path(key_d[len("@ext:"):]) if key_d.startswith("@ext:") else (self.workspace / key_d)
                with contextlib.suppress(OSError):
                    if dpath.is_dir() and not dpath.is_symlink():
                        dpath.rmdir()
                        result["removed_dirs"] += 1

        result["ok"] = not bool(result["errors"])
        return result

    def cleanup_candidate(self) -> None:
        self._candidate_manifest = None
        with contextlib.suppress(Exception):
            if self.snap_root.exists():
                shutil.rmtree(self.snap_root, ignore_errors=True)
        with contextlib.suppress(OSError):
            self.snap_parent.rmdir()

    def cleanup_all(self) -> None:
        if self._cleaned:
            return
        self._cleaned = True
        self.cleanup_candidate()
        with contextlib.suppress(Exception):
            if self.base_root.exists():
                shutil.rmtree(self.base_root, ignore_errors=True)
        with contextlib.suppress(OSError):
            self.base_parent.rmdir()


def list_qa_test_files(tmp_dir: Path | str = "/tmp") -> list[str]:
    base = Path(tmp_dir)
    if not base.exists():
        return []
    return [str(p) for p in sorted(base.glob(f"{QA_TEST_PREFIX}*"))]


def read_qa_test_snippets(tmp_dir: Path | str = "/tmp", max_chars: int = 2_000) -> str:
    """Read compact excerpts of `/tmp/.anton_qa_test*` before `finally:` removes them."""
    chunks: list[str] = []
    used = 0
    for raw in list_qa_test_files(tmp_dir):
        p = Path(raw)
        if not p.is_file() or p.is_symlink():
            continue
        try:
            st = p.stat()
            if st.st_size == 0 or st.st_size > 200_000:
                continue
            data = p.read_bytes()
            if b"\x00" in data:
                continue
            txt = data.decode("utf-8", errors="replace").strip()
        except OSError:
            continue
        if not txt:
            continue
        rem = max_chars - used
        if rem < 120:
            break
        block = f"--- {raw} ---\n{txt[: rem - 40]}"
        if len(txt) > rem - 40:
            block += "\n... [test script truncated]"
        chunks.append(block)
        used += len(block) + 2
    return "\n\n".join(chunks)


def cleanup_qa_test_files(tmp_dir: Path | str = "/tmp") -> int:
    removed = 0
    for raw in list_qa_test_files(tmp_dir):
        p = Path(raw)
        with contextlib.suppress(OSError):
            if p.is_symlink() or p.is_file():
                p.unlink()
                removed += 1
            elif p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
                removed += 1
    return removed


# ---------------------------------------------------------------------------
# Zero-token deterministic pre-exit fact gate
# ---------------------------------------------------------------------------

def _is_candidate_deliverable_path(raw: str) -> bool:
    if not raw or len(raw) < 3 or len(raw) > 160:
        return False
    if "://" in raw or raw.startswith(("http:", "https:", "ftp:", "-", "~")):
        return False
    if any(ch in raw for ch in ("*", "?", "<", ">", "{", "}", "[", "]", "$", "|", ";", " ")):
        return False
    if raw.startswith(_SYSTEM_PATH_PREFIXES) or raw in ("/", ".", ".."):
        return False
    name = Path(raw).name
    if "." not in name or name.startswith(".") or name.endswith("."):
        return False
    ext = Path(name).suffix.lower()
    if not (2 <= len(ext) <= 10) or not ext[1:].isalnum():
        return False
    stem = Path(name).stem
    if not stem or stem.isdigit() or re.fullmatch(r"v\d+(?:\.\d+)*", name, re.I):
        return False
    return True


def extract_required_deliverable_paths(instruction: str, workspace: Path) -> list[Path]:
    """Conservatively extract explicitly required output file paths from `instruction`."""
    if not instruction:
        return []
    found: list[Path] = []
    seen: set[str] = set()
    ws_resolved = workspace.resolve()

    for sent in _DELIVERABLE_SENTENCE_SPLIT_RE.split(instruction):
        s = sent.strip()
        if not s or not _DELIVERABLE_VERB_RE.search(s):
            continue
        if _DELIVERABLE_NEGATION_RE.search(s):
            continue
        for m in _DELIVERABLE_PATH_RE.finditer(s):
            raw = next((g for g in m.groups() if g), "")
            if not raw:
                continue
            raw = raw.rstrip(".,:;)")
            if not _is_candidate_deliverable_path(raw):
                continue
            prefix = s[: m.start()]
            verb = _DELIVERABLE_VERB_RE.search(prefix)
            if not verb:
                continue
            if _DELIVERABLE_INPUT_ONLY_RE.search(prefix[-60:]):
                continue
            # Bare filenames can also be inputs ("write a summary of input.csv").
            # Require an adjacent output verb or an explicit destination.
            if m["relative"] and prefix[verb.end():].strip(" \t:=") and not _OUTPUT_LOCATION_RE.search(prefix):
                continue
            p = Path(raw)
            if not p.is_absolute():
                if ":" in raw:
                    continue
                resolved = (ws_resolved / p).resolve()
            else:
                resolved = p.resolve()
            key = str(resolved)
            if key not in seen:
                seen.add(key)
                found.append(resolved)
                if len(found) >= 8:
                    return found
    return found


def _find_git_root(path: Path) -> Path | None:
    cur = path.parent if path.is_file() else path
    for _ in range(12):
        if (cur / ".git").exists():
            return cur
        if cur.parent == cur:
            break
        cur = cur.parent
    return None


def _git_dirty_paths(repo_root: Path) -> set[Path] | None:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain", "-z", "-uall"],
            capture_output=True,
            timeout=3,
        )
        if res.returncode != 0:
            return None
        dirty: set[Path] = set()
        raw_items = res.stdout.split(b"\x00")
        i = 0
        while i < len(raw_items):
            entry = raw_items[i]
            i += 1
            if len(entry) < 4:
                continue
            code = entry[:2]
            rel = entry[3:].decode("utf-8", errors="surrogateescape")
            if rel:
                dirty.add((repo_root / rel).resolve())
            if code[:1] in (b"R", b"C") and i < len(raw_items):
                i += 1
        return dirty
    except Exception:
        return None


def check_modified_file_syntax(paths: list[Path]) -> list[str]:
    """Validate syntax of agent-authored/dirty `.py`, `.json`, `.xml`, and `.sh` files."""
    errors: list[str] = []
    bash_exe = _bash_executable()
    git_dirty_cache: dict[Path, set[Path] | None] = {}
    candidates: list[Path] = []
    for p in paths:
        if not p.is_file() or p.is_symlink():
            continue
        ext = p.suffix.lower()
        if ext not in (".py", ".json", ".xml", ".sh"):
            continue
        resolved = p.resolve()
        git_root = _find_git_root(resolved)
        if git_root is not None:
            if git_root not in git_dirty_cache:
                git_dirty_cache[git_root] = _git_dirty_paths(git_root)
            dirty = git_dirty_cache[git_root]
            if dirty is not None and resolved not in dirty:
                continue
        candidates.append(p)

    if len(candidates) > 25:
        return errors

    for p in candidates:
        ext = p.suffix.lower()
        try:
            st = p.stat()
            if st.st_size == 0 or st.st_size > _MAX_SYNTAX_CHECK_BYTES:
                continue
            raw = p.read_bytes()
        except OSError:
            continue
        if ext == ".py":
            try:
                text = raw.decode("utf-8")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    compile(text, str(p), "exec")
            except (UnicodeDecodeError, SyntaxError, ValueError) as exc:
                errors.append(f"Python syntax error in {p}: {exc}")
        elif ext == ".json":
            try:
                json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                errors.append(f"JSON syntax error in {p}: {exc}")
        elif ext == ".xml":
            try:
                ET.fromstring(raw)
            except ET.ParseError as exc:
                errors.append(f"XML parse error in {p}: {exc}")
        elif ext == ".sh":
            try:
                res = subprocess.run(
                    [bash_exe, "-n", str(p)],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if res.returncode != 0:
                    detail = (res.stderr or res.stdout or "").strip().splitlines()
                    msg = detail[0][:200] if detail else f"rc={res.returncode}"
                    errors.append(f"Shell syntax error in {p}: {msg}")
            except Exception:
                pass
    return errors


def run_swe_fact_gate(
    *,
    instruction: str,
    workspace: Path,
    state: SweBashState,
    modified_paths: list[Path],
    require_verified_bash: bool = True,
) -> list[str]:
    """Run zero-token deterministic pre-exit checks. Empty list means all facts pass."""
    issues: list[str] = []

    # 1. Explicitly requested deliverable paths must exist and be non-empty (exempting 0-byte manifests).
    for req_path in extract_required_deliverable_paths(instruction, workspace):
        if req_path.is_dir():
            continue
        if not req_path.exists():
            issues.append(f"Missing required deliverable file: {req_path}")
        else:
            try:
                if (
                    req_path.is_file()
                    and req_path.stat().st_size == 0
                    and req_path.name.lower() not in _ALLOWED_EMPTY_FILENAMES
                ):
                    issues.append(f"Required deliverable file is empty (0 bytes): {req_path}")
            except OSError:
                pass

    # 2. Modified/added .py/.json/.xml/.sh syntax validation.
    issues.extend(check_modified_file_syntax(modified_paths))

    if require_verified_bash:
        # 3. Last bash command must have exited 0.
        if state.last_bash_rc is not None and state.last_bash_rc != 0:
            issues.append(
                f"Last bash command exited with non-zero status rc={state.last_bash_rc}. "
                "Fix any failure and run a clean final end-to-end check exiting 0."
            )

        # 4. No unverified edits since the last successful verification bash call.
        if state.has_unverified_edit:
            edited = ", ".join(state.unverified_edit_paths[-5:]) if state.unverified_edit_paths else "workspace files"
            issues.append(
                f"Unverified file edit(s) detected ({edited}) with no subsequent passing verification "
                "command. Run a fresh end-to-end verification command exiting 0 before concluding."
            )

    return issues


def format_swe_fact_gate_feedback(issues: list[str]) -> str:
    bullet_lines = "\n".join(f"- {item}" for item in issues)
    return (
        "[PRE-EXIT FACT CHECK — ACTION REQUIRED]\n"
        "Automated workspace checks found concrete issues before completion:\n"
        f"{bullet_lines}\n\n"
        "Fix each issue above, run a clean end-to-end verification command exiting 0, "
        "and then provide your final summary."
    )


# ---------------------------------------------------------------------------
# Execution-grounded blind QA breaker helpers
# ---------------------------------------------------------------------------

def compute_swe_qa_budget(elapsed_s: float, budget_s: float) -> float:
    """Seconds the check may take: in proportion to the work, and to what is left of a known limit."""
    cap = min(QA_MAX_WALL_CLOCK_S, max(QA_MIN_WALL_CLOCK_S, QA_WALL_CLOCK_FRACTION * float(elapsed_s)))
    if budget_s <= 0.0:
        return cap
    remaining = max(0.0, float(budget_s) - float(elapsed_s))
    return min(cap, QA_REMAINING_FRACTION * remaining)


def should_run_swe_qa_breaker(
    *,
    qa_runs: int,
    turn_rounds: int,
    elapsed_s: float | None,
    budget_s: float,
    has_prompt: bool,
    has_modified_files: bool = False,
    peak_prompt_tokens: int = 0,
    has_explicit_deliverables: bool = False,
    last_run_failed: bool = False,
) -> tuple[bool, str]:
    if qa_runs >= QA_MAX_RUNS or (qa_runs and not last_run_failed):
        return False, "already_ran"
    if not has_prompt:
        return False, "missing_prompt"
    if not has_modified_files:
        return False, "no_modified_files"
    # A short run is not a safe run when the instruction names its output files: that is
    # exactly where a one-character miss of the stated format survives self-verification,
    # because the same context wrote both the artifact and the check.
    if (
        turn_rounds < QA_MIN_TOOL_ROUNDS
        and peak_prompt_tokens < QA_MIN_PEAK_PROMPT_TOKENS
        and not has_explicit_deliverables
    ):
        return False, "below_min_complexity"
    if budget_s > 0.0 and elapsed_s is not None:
        if elapsed_s >= QA_MAX_ELAPSED_FRACTION * budget_s:
            return False, "elapsed_over_70pct"
        remaining = max(0.0, budget_s - elapsed_s)
        if remaining < QA_MIN_REMAINING_S:
            return False, "remaining_under_180s"
        if compute_swe_qa_budget(elapsed_s, budget_s) < QA_MIN_BUDGET_S:
            return False, "insufficient_qa_budget"
    return True, ""


def swe_qa_tools_schema() -> list[dict]:
    """Bash-only tool schema for the blind QA sub-session."""
    return [
        {
            "name": SWE_BASH_TOOL.name,
            "description": SWE_BASH_TOOL.description,
            "input_schema": SWE_BASH_TOOL.input_schema,
        }
    ]


def build_swe_qa_system_prompt(budget_s: float = QA_MIN_WALL_CLOCK_S) -> str:
    """Prompt for the blind execution-grounded QA breaker."""
    return (
        "You are an independent QA breaker verifying an unverified candidate implementation in "
        "a fresh blind context. Its author already believes it is correct and may have tested it "
        "only in the ways it works. Do NOT trust claims, comments, or tests found in the workspace.\n\n"
        f"RULES (budget: <= {QA_MAX_TOOL_ROUNDS} bash calls, about {int(budget_s)}s in total)\n"
        "1. Never modify, create, or delete workspace files. Put all test scripts strictly under "
        "`/tmp/.anton_qa_test.*` (e.g., `/tmp/.anton_qa_test.py` or `/tmp/.anton_qa_test.sh`). Run a "
        "program that writes files on a copy under `/tmp/.anton_qa_test.d/`.\n"
        "2. Inspect the files in call 1. Then list every separate requirement of the instruction, "
        "including limits, units, ordering, rounding, edge rules, and what must stay unchanged. Test each "
        "one by running something; reading the code does not count as a test.\n"
        "3. Test the instruction's literal wording, not a paraphrase of it: quote the requirement "
        "verbatim in your check and compare the artifact against those exact characters — exact "
        "literal strings and punctuation, exact file and field names, exact flags, exact units and "
        "scaling. A deliverable that satisfies a reasonable restatement of a requirement but not "
        "the characters the instruction gives is a FAIL.\n"
        "4. Where the instruction fixes a metric, formula, or reference implementation, check "
        "against that one. Do not accept an alternative that scores better by some other measure.\n"
        "5. A program must work on inputs it has not seen. Passing on the supplied example proves "
        "little: build new inputs whose right answer you know, unlike the example in size, order, "
        "position, and special cases the instruction allows, and compare.\n"
        "6. For a produced answer or data file, compute the result again from the source with your own "
        "code, not the candidate's, and compare every value and every row, including missing ones.\n"
        "7. Look for steps or choices the candidate added that neither the instruction nor the files "
        "call for. If leaving one out changes the result, that is a FAIL: name the step and show both "
        "results. A choice the instruction leaves open, such as how to treat malformed input, is not a defect.\n"
        "8. Confirm any failure breaks the exact wording of the original instruction or rule 7, and is "
        "not an invented requirement or a bug in your test script.\n\n"
        "FINAL LINE\n"
        "Make the test script exit non-zero when a check fails, and report the exact failing command, "
        "violated requirement, and observed vs expected output. End your final line with "
        "`QA_RESULT: PASS` or `QA_RESULT: FAIL`."
    )


def build_swe_qa_user_prompt(
    *,
    original_task_prompt: str,
    workspace: Path | str,
    diff_summary: str,
) -> str:
    """Blind QA prompt containing ONLY the original task prompt and modified file diff summary."""
    return (
        "## Original Task Instruction\n"
        f"{original_task_prompt.strip()}\n\n"
        "## Candidate Workspace State\n"
        f"Working directory: {workspace}\n"
        f"{diff_summary}\n\n"
        "Inspect the deliverables and run concrete adversarial verification scripts under "
        "`/tmp/.anton_qa_test.*` against the requirements above. Do NOT modify workspace files. "
        "End your final line with `QA_RESULT: PASS` or `QA_RESULT: FAIL`."
    )


def parse_swe_qa_verdict(text: str) -> str:
    if not text:
        return "INCONCLUSIVE"
    matches = _QA_VERDICT_LINE_RE.findall(text)
    if matches:
        return matches[-1].upper()
    matches = _QA_VERDICT_ANY_RE.findall(text)
    if matches:
        return matches[-1].upper()
    return "INCONCLUSIVE"


def is_qa_test_command(command: str) -> bool:
    return QA_TEST_PREFIX in (command or "")


def _is_qa_script_self_error(output: str) -> bool:
    if not output:
        return True
    if _QA_SCRIPT_SYNTAX_ERR_RE.search(output):
        return True
    if _QA_SCRIPT_NOT_FOUND_RE.search(output):
        return True
    return False


def evaluate_swe_qa_wakeup(
    *,
    raw_verdict: str,
    qa_bash_calls: int,
    any_rc_nonzero: bool,
    last_test_rc: int | None,
    last_test_output: str,
) -> tuple[bool, str, bool]:
    """Return `(woke_solver, final_verdict, qa_rc_fail)`.

    A FAIL report counts once QA ran something: `cmd | tail` and `cmd; echo $?` hide the exit code.
    Without a verdict, only a failed `/tmp/.anton_qa_test*` script with output counts.
    """
    verdict = (raw_verdict or "INCONCLUSIVE").upper()
    if qa_bash_calls < 1:
        if verdict == "FAIL":
            return False, "FAIL_NO_EXEC", False
        return False, verdict, False

    if verdict == "PASS":
        return False, "PASS", False

    test_rc_failed = (
        last_test_rc is not None
        and last_test_rc != 0
        and bool((last_test_output or "").strip())
        and not _is_qa_script_self_error(last_test_output)
    )
    if verdict == "FAIL":
        return True, "FAIL", any_rc_nonzero or test_rc_failed

    # QA hit TIMEOUT / MAX_ROUNDS / INCONCLUSIVE / ERROR right after its
    # adversarial test script failed with concrete output.
    if test_rc_failed:
        return True, f"{verdict}_RC_FAIL", True

    return False, verdict, False


def format_swe_qa_unrestored(errors: list[str]) -> str:
    """Tell the solver which files the check changed and could not put back."""
    listed = "\n".join(f"- {item}" for item in errors[:10])
    return (
        "[QA NOTICE: the independent check changed files it could not restore. Recreate or repair "
        f"them before you finish:\n{listed}]"
    )


def build_swe_qa_wakeup_message(
    *,
    report_text: str,
    exec_snippets: list[str],
    test_script_excerpt: str,
    final_verdict: str,
) -> str:
    parts: list[str] = [
        f"[INDEPENDENT QA BREAKER — CONCRETE FAILURE DETECTED ({final_verdict})]",
        "An independent blind QA pass ran adversarial checks against your deliverables and "
        "observed a concrete test failure. (The workspace was restored to your candidate "
        "state and temporary QA test files were removed.)",
    ]
    clean_report = (report_text or "").strip()
    if clean_report:
        if len(clean_report) > 3_500:
            clean_report = clean_report[:3_460] + "\n... [QA report truncated]"
        parts.append(f"## QA Failure Report\n{clean_report}")
    if exec_snippets:
        joined = "\n\n".join(exec_snippets[-2:])
        if len(joined) > 3_000:
            joined = joined[-2_960:]
        parts.append(f"## Observed Failing QA Command Output\n{joined}")
    if test_script_excerpt:
        parts.append(f"## QA Adversarial Test Script Excerpt\n{test_script_excerpt}")
    parts.append(
        "Action required: Reproduce this failure, verify it reflects an actual requirement in "
        "the original instruction (ignore any assertion that contradicts the original prompt), "
        "fix the root cause cleanly without breaking existing requirements, re-run end-to-end "
        "verification exiting 0, clean up temporary workspace scratch files, and provide your "
        "final summary."
    )
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Lean unthrottled Engineering Contract prompt (~380-430 tokens)
# ---------------------------------------------------------------------------

SWE_STREAM_MAX_CALL_S = 420.0
SWE_STREAM_MIN_CALL_S = 90.0
SWE_STREAM_REMAINING_FRACTION = 0.45
SWE_STREAM_MAX_RECOVERIES = 2
# With no known limit, one reply may think this long before it has to act.
SWE_THINK_MAX_S = 180.0
SWE_THINK_MAX_CUTS = 2
SWE_THINK_KEPT_CHARS = 8_000


def compute_swe_stream_call_timeout(
    *,
    elapsed_s: float | None,
    budget_s: float,
) -> float:
    """Return wall-clock ceiling (seconds) for a single SWE LLM stream call so one stall cannot consume the task."""
    if budget_s > 0.0 and elapsed_s is not None:
        rem = max(0.0, float(budget_s) - float(elapsed_s))
        if rem <= 30.0:
            return max(20.0, rem)
        return min(SWE_STREAM_MAX_CALL_S, max(SWE_STREAM_MIN_CALL_S, rem * SWE_STREAM_REMAINING_FRACTION))
    return SWE_STREAM_MAX_CALL_S


def format_swe_thinking_note(reason: str, thinking: str) -> str:
    """Tell the model why its reply was stopped, and hand back the end of what it had thought."""
    kept = (thinking or "").strip()[-SWE_THINK_KEPT_CHARS:]
    tail = f" Your thinking so far ended with:\n<thinking_so_far>\n{kept}\n</thinking_so_far>\nContinue from it, do not start over." if kept else ""
    return (
        f"\n\n[{reason}{tail} Keep thinking concise and immediately emit your next concrete bash or "
        "edit_file call: try the idea on a small case or save a first version, then go on from the result.]"
    )


def build_swe_system_prompt(working_dir: Path | str) -> str:
    """Lean, unthrottled engineering-contract system prompt for headless SWE mode."""
    budget_s = agent_timeout_seconds()
    time_line = (
        f"Time limit: {_format_duration(budget_s)} ({int(round(budget_s))}s). "
        "Plan implementation and verification to finish cleanly within this budget.\n"
        if budget_s > 0.0
        else "Time limit: unknown. The work can be stopped without warning, so plan the long steps: test "
        "on a small case first, then start the full run early, in the background with a log if it can "
        "outlast one bash call, and get a complete result to its final path early. Do not cut required "
        "work short to save time.\n"
    )
    return (
        "You are an autonomous software engineering agent working directly in a Linux container.\n"
        f"Initial working directory: {working_dir}\n"
        f"{time_line}\n"
        "TOOLS\n"
        "- `bash`: Non-interactive `/bin/bash` with real PATH and persistent `cwd` (shell vars/exports "
        "do not persist across calls). Output is ANSI/CR-cleaned and head+tail truncated at ~9K chars; "
        "`timeout_s` clamps to remaining wall-clock budget.\n"
        "- `edit_file`: Targeted exact-match edits to existing text files (prefer over full rewrites).\n"
        "- `read_image`: Visually inspect image files directly.\n"
        "- `prepare_finish(verify_command, summary)`: Run deterministic deliverable/syntax checks and "
        "your optional final `verify_command`, then exit immediately with `summary` if everything passes "
        "(saving a full model round-trip).\n\n"
        "ENGINEERING CONTRACT\n"
        "1. Batch & stay compact: Emit tool calls directly without narration; inspect workspace layout, "
        "file sizes (`wc -l`), configs, and toolchains in 1-2 batched `bash` calls. Silence verbose "
        "installs/builds (`-qq`, `--quiet`, `-sS`) or redirect logs to `/tmp/*.log` and print concise "
        "test output (`pytest -q --tb=short`).\n"
        "2. Verify actual conventions directly: Read existing workspace code, build configs, and sample "
        "inputs/outputs before coding — never assume default units, scaling, schemas, CLI flags, "
        "ordering, or formats without checking them in the workspace. A reference implementation, "
        "loader, model definition, or spec in the workspace is the contract: reproduce its pipeline "
        "exactly. When the task states no quality metric, do not pick an alternative because it "
        "scores better on data or a benchmark you chose yourself.\n"
        "3. Deliverable-on-disk first, then refine: Write a clean working end-to-end solution to the "
        "required final output path(s) early, verify it, and only then optimize or refine (keep a "
        "valid working deliverable on disk at all times).\n"
        "4. Scale cleanly for large work: For large files, builds, or compute-heavy jobs, prefer "
        "streaming/line-by-line processing, compiled/vectorized code, and parallel builds (`-j$(nproc)`). "
        "Validate on small cases, benchmark realistic sizes, and poll actively instead of long blind sleeps.\n"
        "5. Non-interactive discipline: Never run interactive TTY commands (`vim`, `less`, `top`, bare REPLs). "
        "Use `edit_file` or quoted heredocs (`cat <<'EOF' > path`). "
        "For daemons/servers, redirect stdio "
        "(`cmd >/tmp/srv.log 2>&1 </dev/null &`), verify readiness, and stop temporary test servers before "
        "finishing unless required to stay up.\n"
        "6. First principles & thorough verification: Solve genuinely from first principles using the "
        "local workspace and standard libraries/tools: never install prebuilt game/puzzle solver binaries "
        "or external oracle engines to outsource core reasoning, never inspect `/tests`, `/logs`, harness "
        "temp directories, or root paths for hidden graders/solutions, and never fetch external benchmark "
        "solutions or fabricate outputs. Before concluding, test EVERY explicit and implicit requirement in a "
        "fresh invocation (paths, exit codes, schemas, precision/tolerances, edge cases, permissions) "
        "and remove temporary workspace scratch files.\n\n"
        "RESPONSE\n"
        "Once all requirements are implemented and verified, either call `prepare_finish(verify_command, summary)` "
        "to verify deliverables and conclude immediately, or reply directly in plain text with a concise final "
        "summary. Never run placeholder `echo`/`true` commands to trigger completion."
    )
