"""LocalScratchpadRuntime — venv-based scratchpad for the CLI."""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import errno
import json
import logging
import os
import hashlib
import re
import secrets
import shutil
import stat
import sys
import tempfile
import threading
import venv
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, TextIO, TypeVar

from anton.core.artifacts.preview_policy import PreviewPolicy, preview_policy_json
from anton.core.artifacts.staging import cloud_staging_root
from anton.core.backends.base import ApiKeySupplier, Cell, ScratchpadRuntime, scrub_cell, stopped_line
from anton.core.backends.index_proxy import IndexProxy, Transport
from anton.core.backends.seatbelt import SeatbeltSandbox, SeatbeltUnavailable
from anton.core.backends.sandbox import (
    CellSandbox,
    SandboxUnavailable,
    SandboxedSpawn,
    agent_env,
    index_insecure_hosts,
    server_index_urls,
    index_transport,
    routed_index_options,
    overlay_for_agent_code,
    parent_value_passes,
    validate_pad_name,
)
from anton.core.backends.user_text import UserText, UserTextReader
from anton.core.backends.uv_config import routed_uv_config
from anton.core.backends.wire import (
    CELL_DELIM,
    CELL_IMAGES_MARKER,
    CELL_VIDEOS_MARKER,
    CELL_AUDIO_MARKER,
    CELL_TOKEN_MARKER,
    CELL_GUARD_MARKER,
    CELL_TRACE_MARKER,
    CELL_ACCOUNTING_MARKER,
    CALL_RECORD_MARKER,
    CALL_RECORD_PART_MARKER,
    CALL_RECORD_CHUNK_CHARS,
    CALL_RECORD_MAX_PARTS,
    GATEWAY_REQUEST_MARKER,
    GATEWAY_ATTEMPT_MARKER,
    CELL_USER_TEXT_MARKER,
    ARTIFACTS_ROOT_ENV,
    ARTIFACTS_STAGING_ENV,
    HEARTBEAT_MARKER,
    IMAGE_MARKER,
    IMAGE_MODEL_ENV,
    VIDEO_MARKER,
    VIDEO_MODEL_ENV,
    AUDIO_MARKER,
    INSTALL_END_MARKER,
    INSTALL_START_MARKER,
    CLASSIFY_ENV,
    INTERNET_RESEARCH_ENV,
    PREVIEW_POLICY_ENV,
    WEB_SEARCH_ENV,
    SEARCH_API_KEY_ENV,
    SEARCH_BASE_URL_ENV,
    SEARCH_PRIVATE_ENV,
    SEARCH_PROVIDER_ENV,
    LAST_OUTPUT_NAME,
    MAX_OUTPUT,
    SAVED_WHOLE_NOTE,
    TAIL_OUTPUT,
    WHOLE_OUTPUT_MAX,
    cut_output,
    NOTHING_KEPT,
    OUTPUT_DIR_ENV,
    PROGRESS_MARKER,
    STDOUT_CHUNK_MARKER,
    STDOUT_SCRUB_MARGIN,
    USAGE_MARKER,
    USAGE_MARKER_ENV,
    USER_TEXT_MARKER,
    WEB_SOURCES_MARKER,
    result_markers,
)
from anton.core.llm.endpoints import mindshub_url_over_https
from anton.core.llm.call_usage import ProviderUsageRecord, current_usage_observer
from anton.core.llm.images import current_turn_images
from anton.core.llm.audio import PROFILE_KEYS as AUDIO_PROFILE_KEYS
from anton.core.llm.audio import current_turn_audio
from anton.core.llm.audio import profile_env_name as audio_profile_env_name
from anton.core.llm.videos import current_turn_videos
from anton.core.llm.provider import (
    USAGE_LOG_ENV,
    Usage,
    StreamWebSources,
    log_usage_record,
    scratchpad_usage_record,
    usage_log_enabled,
)
from anton.core.llm.tracing import get_trace_context, trace_context_to_json
from anton.core.llm.web_sources import MAX_CITED_URLS, MAX_WEB_SOURCES, web_sources_event
from anton.core.settings import CoreSettings
from anton.utils.datasources import (
    exact_secret_prefix_at_end,
    exact_secret_suffix_at_start,
    longest_exact_secret,
    redact_cut_exact_secrets,
    scrub_output,
)
from anton.core.backends.utils import compute_timeouts
from anton.utils.nofollow import (
    make_dirs_nofollow,
    open_read_nofollow,
    replace_text_nofollow,
    rmtree_nofollow,
    unlink_matching_nofollow,
    write_text_nofollow,
)
from anton.utils.private_dir import holds_left_unread, private_home_requested

if TYPE_CHECKING:
    from anton.core.tools.web_tools import ExternalSearch

logger = logging.getLogger(__name__)

_BOOT_SCRIPT_PATH = Path(__file__).parent / "scratchpad_boot.py"
# Holds the host's current coding key, inside the pad's venv folder.
_CREDENTIAL_FILE = "scratchpad.credential"

# Bound on a killed cell's reported salvage, so a killed cell can never report
# more stdout than a successful one would have.
_SALVAGE_MAX = MAX_OUTPUT

# Raw salvage kept for the scrub, past which the oldest whole chunks are dropped.
_SALVAGE_RAW_MAX = 4 * _SALVAGE_MAX
# The longest line read from a pad. A cell's result is one JSON line, where a
# character outside ASCII takes 6 or 12 bytes, so asyncio's 64 KiB is too short.
_PAD_LINE_MAX = 16 * 1024 * 1024
# The longest `WEB_SOURCES_MARKER` line read; the pad's own stays within MAX_WEB_SOURCES_JSON.
_WEB_SOURCES_LINE_MAX = 64 * 1024


def _add_salvage_chunk(chunks: list[str], chunk: str) -> bool:
    """Append a salvaged stdout chunk, dropping the oldest past `_SALVAGE_RAW_MAX`.

    Mutates `chunks` in place. Returns whether any chunk was dropped.
    """
    chunks.append(chunk)
    total = sum(len(c) for c in chunks)
    dropped = False
    while total > _SALVAGE_RAW_MAX and len(chunks) > 1:
        total -= len(chunks.pop(0))
        dropped = True
    return dropped


def _record_pad_image(raw: str) -> None:
    """Count one pad image line against the running turn's budget and books.

    Only counts reach the host: the line comes from a process running cell code.
    """
    budget = current_turn_images()
    if budget is None:
        return
    try:
        sent = json.loads(raw)
    except json.JSONDecodeError:
        return
    if not isinstance(sent, dict):
        return

    def count(key: str) -> int:
        value = sent.get(key)
        return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0

    try:
        if sent.get("event") == "sent":
            budget.take()
        elif sent.get("event") == "usage":
            model = sent.get("model")
            budget.record_usage(
                model if isinstance(model, str) else "",
                Usage(
                    input_tokens=count("input"),
                    output_tokens=count("output"),
                    image_input_tokens=count("image_input"),
                    image_output_tokens=count("image_output"),
                ),
            )
    except Exception:
        # The books must never fail the cell they count.
        logger.warning("could not book a scratchpad image call", exc_info=True)


def _record_pad_video(raw: str) -> None:
    """Count one accepted pad video job against the running turn's allowance.

    Only the seconds reach the host: the line comes from a process running cell code.
    """
    budget = current_turn_videos()
    if budget is None:
        return
    try:
        sent = json.loads(raw)
    except json.JSONDecodeError:
        return
    if not isinstance(sent, dict) or sent.get("event") != "sent":
        return
    seconds = sent.get("seconds")
    if not isinstance(seconds, int) or isinstance(seconds, bool) or seconds < 0:
        return
    try:
        budget.take(seconds)
    except Exception:
        logger.warning("could not count a scratchpad video call", exc_info=True)


def _record_pad_audio(raw: str) -> None:
    """Count one pad audio call that made audio against the running turn's allowance."""
    budget = current_turn_audio()
    if budget is None:
        return
    try:
        sent = json.loads(raw)
    except json.JSONDecodeError:
        return
    if not isinstance(sent, dict) or sent.get("event") != "sent":
        return
    try:
        budget.take()
    except Exception:
        logger.warning("could not count a scratchpad audio call", exc_info=True)


def _pad_web_sources(raw: str) -> StreamWebSources | None:
    """The pages a cell's web_search() found, from its `WEB_SOURCES_MARKER` line, or None.

    The line comes from a process running cell code, so it is bounded, then
    capped and cut to the event's limits, and only then scrubbed like the
    cell's printed text; a source whose URL the scrub would change is left out.
    The session sets the cell's tool_use id.
    """
    if len(raw) > _WEB_SOURCES_LINE_MAX:
        # The pad's own line is far shorter; a longer one was forged.
        return None
    try:
        sent = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(sent, dict):
        return None
    sources = sent.get("sources")
    cited = sent.get("cited_urls")
    # Normalized first: it keeps at most MAX_WEB_SOURCES sources and cuts every
    # string, so the scrub below never runs over more than the event can hold.
    capped = web_sources_event(
        tool_use_id=None,
        query=sent.get("query"),
        sources=sources[: MAX_WEB_SOURCES * 4] if isinstance(sources, list) else [],
        cited_urls=cited[: MAX_CITED_URLS * 4] if isinstance(cited, list) else [],
    )
    if capped is None:
        return None
    kept = [
        {key: scrub_output(value) if isinstance(value, str) else value for key, value in source.items()}
        for source in capped.sources
        if scrub_output(source["url"]) == source["url"]
    ]
    return web_sources_event(
        tool_use_id=None,
        query=scrub_output(capped.query) if capped.query else None,
        sources=kept,
        cited_urls=[url for url in capped.cited_urls if scrub_output(url) == url],
    )


def _salvage_tail(chunks: list[str], dropped: bool) -> str:
    """Join salvaged stdout chunks, scrub them, then keep the last `_SALVAGE_MAX` characters.

    Chunks split wherever a heartbeat fell, so after a drop the kept text can
    start partway through a saved secret or with a token whose key was dropped,
    and the last chunk can end partway through a saved secret. The scrub runs
    first, then both edges go. Returns the text, led by a note when it is partial.
    """
    scrubbed = scrub_output("".join(chunks))
    cut = exact_secret_prefix_at_end(scrubbed)
    scrubbed = scrubbed[: len(scrubbed) - cut]
    if dropped:
        scrubbed = scrubbed[exact_secret_suffix_at_start(scrubbed) :]
        scrubbed = _without_orphan_region(scrubbed)
    tail = scrubbed[-_SALVAGE_MAX:]
    if tail and (dropped or cut or len(scrubbed) > _SALVAGE_MAX):
        return "(truncated to most recent output)\n" + tail
    return tail


def _stderr_end(raw: str, total: object) -> str:
    """A cell's stderr. When the pad sent only its end (`total` is the whole
    length), the cut start may hold part of a secret, so that edge goes."""
    if not isinstance(total, int) or isinstance(total, bool) or not isinstance(raw, str) or total <= len(raw):
        return raw
    scrubbed = scrub_output(raw)
    scrubbed = _without_orphan_region(scrubbed[exact_secret_suffix_at_start(scrubbed) :])
    if not scrubbed:
        return (
            "... (stderr withheld: its last characters hold too few line breaks to scrub safely, "
            f"as with very long lines; {total} chars total)"
        )
    return f"(stderr cut to its last {len(scrubbed):,} of {total:,} characters)\n{scrubbed}"


def _without_orphan_region(text: str) -> str:
    """Drop the partial first line and the next two non-blank lines.

    The scrub pairs a key with its value across any whitespace on both sides of
    the `:` or `=`, so a key on the partial line can have its separator and its
    value on the next two non-blank lines; the value's opening quote sits on
    the value's own line.
    """
    end = text.find("\n")
    for _ in range(2):
        if end == -1:
            return ""
        start = end + 1
        while start < len(text) and text[start].isspace():
            start += 1
        end = text.find("\n", start)
    return text[end + 1 :] if end != -1 else ""


# The liveness heartbeat (ENG-578) proves a quiet cell is alive but not that
# it's progressing, so a wedged cell stays silent — for as long as
# cell_total_max — unless we say something. First notice no earlier than
# this many seconds of silence, then no more often than this (ENG-1324).
_QUIET_NOTICE_AFTER = 60.0
_QUIET_NOTICE_EVERY = 60.0

# Extra headroom on top of cell_install_timeout while an in-cell auto-install
# runs: the worker enforces the budget itself and reports a named install
# error, so the parent's windows must outlast the worker's timer for that
# error to win the race against a generic kill (ENG-1275).
_INSTALL_GRACE = 30.0


def _read_boot_script() -> str:
    """Read the boot script as UTF-8 explicitly.

    It contains non-ASCII (…, —), so a host-locale-default read (e.g. GBK on
    Chinese Windows) crashes with a codec error before the scratchpad can start
    (ENG-824). Kept as a helper so the explicit encoding is pinned by a test.
    """
    return _BOOT_SCRIPT_PATH.read_text(encoding="utf-8")


def _encode_cell_payload(payload: str) -> bytes:
    """Encode the cell payload sent to the scratchpad subprocess.

    ``errors="surrogateescape"`` rather than a strict UTF-8 encode: model-written
    cell code can embed a filesystem path that ``os.fsdecode`` surrogate-escaped
    when it couldn't decode the path bytes on a non-UTF-8 host (e.g. a pt-BR
    ``Área de Trabalho`` or an emoji path on Windows → lone surrogates in
    U+DC80..U+DCFF). A strict encode raises ``UnicodeEncodeError: surrogates not
    allowed`` here and takes down the whole session before the code reaches the
    subprocess — the encode-side sibling of ENG-824's decode crash (ENG-940).

    ``surrogateescape`` (not ``surrogatepass``) is deliberate: it's the inverse
    of the ``os.fsdecode`` that created these surrogates, so it restores the
    original path bytes, and it matches how the subprocess — which always runs
    in UTF-8 mode (``_utf8_env``) and so decodes stdin with ``surrogateescape``
    — reads them back. ``surrogatepass`` would emit the 3-byte CESU form that the
    subprocess's ``surrogateescape`` decode then re-mangles, so the path would
    not survive intact.
    """
    return payload.encode("utf-8", errors="surrogateescape")


def _is_cloud_turn_state(key: str) -> bool:
    return key == "ANTON_CLOUD_TURN" or key.startswith(("ANTON_CLOUD_DATASOURCE_", "ANTON_CLOUD_CUSTOM_API_"))


def _apply_workspace_overlay(env: dict[str, str], overlay: dict[str, str] | None) -> list[str]:
    """Lay the workspace overlay over ``env`` in place; return the keys it set.

    Ordinary keys are only-if-unset, as ``apply_env_to_process`` was, so a
    project .env can neither replace PATH nor a key this process already holds.
    On a filtered pad, ``_overlay_where_the_filter_drops_the_parent`` later
    replaces the held keys whose value the filter drops.
    The per-turn cloud state is the exception: whatever a previous cloud
    runtime left in the parent environment is dropped first and the overlay's
    values replace it, so a stale correlation id or connection set never reaches a pad.
    """
    for key in list(env):
        if _is_cloud_turn_state(key):
            del env[key]
    applied: list[str] = []
    for key, value in (overlay or {}).items():
        if _is_cloud_turn_state(key) or key not in env:
            env[key] = value
            applied.append(key)
    return applied


def _overlay_where_the_filter_drops_the_parent(
    env: dict[str, str], overlay: dict[str, str] | None, applied: list[str], *, host_basics: bool
) -> list[str]:
    """Give a held key the workspace overlay's value when the filter drops the parent's.

    Without it such a key reaches agent code with neither value. Runs on the
    env just before the filter, so nothing that configures the pad reads the
    overlay's value. ``applied`` holds the keys the overlay already set.
    Mutates ``env``; returns the keys it replaced.
    """
    replaced: list[str] = []
    for key, value in (overlay or {}).items():
        if key in env and key not in applied and not parent_value_passes(key, host_basics=host_basics):
            env[key] = value
            replaced.append(key)
    return replaced


_WINDOWS = sys.platform == "win32"


def _seatbelt_refusal(stderr: str) -> str | None:
    """The reason sandbox-exec gave for not starting the target, or None.

    It prints its own errors (a profile it can't apply, a sandbox it can't
    enter) as ``sandbox-exec: ...`` before running anything. One that couldn't
    exec the target itself (``execvp() ... failed``) is about the venv, not
    the sandbox, so it is not a refusal.
    """
    first = stderr.splitlines()[0] if stderr else ""
    if first.startswith("sandbox-exec:") and "execvp()" not in first:
        return first
    return None


def _utf8_env(base: "os._Environ[str] | dict[str, str]") -> dict[str, str]:
    """A copy of ``base`` with Python UTF-8 mode forced for the scratchpad
    subprocess.

    The parent may run under a non-UTF-8 host locale (e.g. GBK/cp936 on
    Chinese Windows). Without this, the child interpreter inherits that code
    page and every ``open()``/``print()``/stdio defaults to it — so reading the
    boot script or emitting non-ASCII output crashes (ENG-824). ``setdefault``
    so an explicit operator override still wins.

    Only ``PYTHONUTF8`` is set: UTF-8 mode already makes open()/filesystem/stdio
    UTF-8 with the lenient ``surrogateescape`` stdio handler. We deliberately do
    NOT also set ``PYTHONIOENCODING`` — a bare value downgrades the stdio error
    handler back to ``strict`` (verified), which would re-introduce a crash on
    exotic output rather than round-tripping it.
    """
    env = dict(base)
    env.setdefault("PYTHONUTF8", "1")
    return env


def _replace_ds_env(env: dict[str, str], *, ds_env: dict[str, str]) -> None:
    """Drop every inherited ``DS_*`` from ``env`` in place, then add ``ds_env``."""
    for key in [k for k in env if k.startswith("DS_")]:
        del env[key]
    env.update(ds_env)


def _clip_stdout(raw: str, total: int, cwd_note: str, raw_tail: str, *, saved: bool) -> str:
    """Scrub a cell's stdout over `WHOLE_OUTPUT_MAX`, cut it to `MAX_OUTPUT`, then append the cwd note.

    The worker sends the start and the end of the output. When they do not
    make up all of it, the cut at the end of `raw` can split a secret the
    scrub then cannot match. That piece is in the last margin, or the longest
    exact-match secret if longer, of the scrubbed text; measured from the end
    because the scrub changes lengths, so it goes. `raw_tail` gets the same
    care at its cut start as `_salvage_tail`, which leaves little or none of
    it when lines are long; the start of the output then fills the limit.
    `saved` says whether the pad kept the whole output in `LAST_OUTPUT_NAME`.
    The pad decides that by the length before the scrub, so output the scrub
    brings within `WHOLE_OUTPUT_MAX` is shown whole with `SAVED_WHOLE_NOTE`.
    """
    if total <= len(raw) + len(raw_tail):
        raw += raw_tail[len(raw) - total :] if total > len(raw) else ""
        raw_tail = raw
    whole = total == len(raw)
    text = scrub_output(raw)
    if not whole or len(text) > WHOLE_OUTPUT_MAX:
        if whole:
            tail = text[-TAIL_OUTPUT:]
        else:
            tail = scrub_output(raw_tail)
            tail = tail[exact_secret_suffix_at_start(tail) :]
            tail = _without_orphan_region(tail)[-TAIL_OUTPUT:]
        if not tail.strip():
            tail = ""
        keep = MAX_OUTPUT - len(tail)
        if not whole:
            unsafe_tail = max(STDOUT_SCRUB_MARGIN, longest_exact_secret())
            keep = min(keep, max(len(text) - unsafe_tail, 0))
        if keep:
            head = text[:keep]
            shown_to, line_start = _cut_in_raw(raw, head)
            tail_from = _tail_start_in_raw(raw_tail, tail, total)
            rest = _next_slice(raw, line_start, tail_from) if saved else None
            text = cut_output(head, tail, omitted=tail_from - shown_to, rest=rest, partial=bool(rest) and rest[1] < tail_from)
        else:
            text = f"... (output withheld: it could not be scrubbed safely, {total} chars total)"
    elif saved:
        text += ("\n" if text and not text.endswith("\n") else "") + SAVED_WHOLE_NOTE
    if cwd_note:
        text += ("\n" if text and not text.endswith("\n") else "") + cwd_note
    return text


def _redact_cut_secrets(text: str) -> str:
    """Scrub `text` a cell printed or raised from a slice of `LAST_OUTPUT_NAME`, where a cut can split a secret."""
    return redact_cut_exact_secrets(scrub_output(text))


def _cut_in_raw(raw: str, head: str) -> tuple[int, int]:
    """Return where in `raw` its scrubbed start `head` ends, and where a slice that goes on from there starts.

    The slice starts with the line the cut fell in, so a row stays readable
    and a token on it keeps the key the scrub knows it by. A line longer than
    `STDOUT_SCRUB_MARGIN` is not repeated. The scrub changes lengths but adds
    no line breaks, so counting those finds the line. Where the exact place in
    it is unknown, both positions are at or before it: the slice can repeat
    text, not skip it.
    """
    line_start = 0
    for _ in range(head.count("\n")):
        line_start = raw.index("\n", line_start) + 1
    if raw.startswith(head):
        end = len(head)
    else:
        last = head[head.rfind("\n") + 1 :][-64:]
        found = raw.find(last, line_start)
        end = found + len(last) if found != -1 else line_start
    return end, line_start if end - line_start <= STDOUT_SCRUB_MARGIN else end


def _tail_start_in_raw(raw_tail: str, tail: str, total: int) -> int:
    """Return where in the whole stdout its scrubbed end `tail` starts, or a later place when the scrub changed it."""
    if not raw_tail.endswith(tail):
        start = len(raw_tail)
        for _ in range(tail.count("\n")):
            start = raw_tail.rindex("\n", 0, start)
        tail = raw_tail[start + 1 :]
    return total - len(tail)


def _next_slice(raw: str, start: int, tail_from: int) -> tuple[int, int]:
    """Return the slice from `start` to the kept end, or when that is over `MAX_OUTPUT`, to the last line that fits.

    Whole lines, so the slice after it does not start between a key and its value,
    unless that would leave under half of `MAX_OUTPUT`; then the whole limit.
    """
    end = start + MAX_OUTPUT
    if tail_from <= end:
        return start, tail_from
    # `raw` holds only part of the output, so a very long line after the cut
    # can leave a line break just after `start`: a slice that short is no use.
    line_end = raw.rfind("\n", start, end) + 1
    return start, line_end if line_end - start >= MAX_OUTPUT // 2 else end


def _inherited_requirements(requirements: list[str]) -> list[str]:
    """The bare names in `requirements` the pad already has from this interpreter.

    A pad sees this interpreter's site-packages, through `_parent_venv.pth` or
    as its system site-packages, but `uv pip install --python <pad>` does not
    look there: it would install a second, unpinned copy into the pad that then
    shadows the one the image or app pinned. A requirement with a version,
    extras or a marker is a deliberate request and still goes to the installer.

    Only a distribution whose installed files show it imports from the folder
    itself counts. One that needs its own `.pth` file (pywin32, an editable
    install) is not importable in the pad, because Python does not read `.pth`
    files in a folder a `.pth` added; and one with no file list can't be
    checked. Both still go to the installer.

    Only the requested names are looked up, so the cost does not grow with the
    number of installed packages.
    """
    import site
    from importlib.metadata import distributions

    from packaging.requirements import InvalidRequirement, Requirement

    def importable_from_the_folder(dist) -> bool:
        files = dist.files
        if not files:
            return False
        return not any(f.suffix == ".pth" and len(f.parts) == 1 for f in files)

    path = site.getsitepackages()
    inherited = []
    for spec in requirements:
        try:
            req = Requirement(spec)
        except InvalidRequirement:
            continue
        if req.specifier or req.extras or req.url or req.marker:
            continue
        if any(importable_from_the_folder(d) for d in distributions(name=req.name, path=path)):
            inherited.append(spec)
    return inherited


# ── Namespace-snapshot layout (ENG-1124) ────────────────────────────────────
# One derivation, shared by the writer (the runtime) and the single-scratchpad
# guard (which needs to know which pads a conversation has already used, across
# turns). Keeping it in one place is the point: if these two disagreed, the guard
# would silently stop firing again.

#: The folders that stand in for scratchpad venvs folders in this process, by the real one (`default_venvs_base`).
_STAND_IN_VENVS: dict[Path, Path] = {}
_STAND_IN_VENVS_GUARD = threading.Lock()


def default_venvs_base(workspace_path: Path | None) -> Path:
    """Where a workspace's scratchpad venvs live, with the saved sessions beside them (`snapshot_dir`).

    When the check of ``~/.anton`` passed over the venvs folder or the
    saved sessions' folder as root's, or an entry in one
    (`anton.utils.private_dir.holds_left_unread`), such as root's link from a
    venv that ``sudo anton`` made to an interpreter another account can
    write, this process keeps its venvs and saved sessions in a private
    temporary folder of its own instead, which it removes at exit: nothing
    of root's there is run or loaded, and the user can't remove root's
    entries for the scratchpad to make them again. Every caller in the
    process gets the same folder, so the runtime and the single-scratchpad
    guard still agree.
    """
    if workspace_path is not None:
        return _venvs_base_in_use(workspace_path / ".anton" / "scratchpad-venvs")
    return _venvs_base_in_use(Path("~/.anton/scratchpad-venvs").expanduser())


def _scratchpad_entry(path: Path, *, directory: bool = True) -> bool:
    """A missing name is available. Existing names must lead directly to local state."""
    try:
        entry = os.lstat(path)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    # Windows name-surrogate tags redirect lookups. Cloud placeholders do not.
    if getattr(entry, "st_reparse_tag", 0) & 0x20000000 or (os.name != "nt" and entry.st_uid != os.getuid()):
        return False
    if directory:
        return stat.S_ISDIR(entry.st_mode)
    return stat.S_ISREG(entry.st_mode) and entry.st_nlink == 1


def _venvs_base_in_use(base: Path) -> Path:
    """``base``, or the folder that stands in for it in this process when the check of ``~/.anton`` passed over an entry there (`default_venvs_base`).

    The stand-in is a private temporary folder, made once and removed at
    exit. `LocalScratchpadRuntime` takes a venvs folder it is given the same
    way.
    """
    roots = (base, base.parent / "scratchpad-sessions")
    private = private_home_requested()
    if all(not holds_left_unread(root) and (not private or _scratchpad_entry(root)) for root in roots):
        return base
    with _STAND_IN_VENVS_GUARD:
        stand_in = _STAND_IN_VENVS.get(base)
        if stand_in is None:
            folder = Path(tempfile.mkdtemp(prefix="anton-scratchpad-"))
            atexit.register(shutil.rmtree, folder, ignore_errors=True)
            stand_in = _STAND_IN_VENVS[base] = folder / base.name
        return stand_in


def _safe_segment(value: str, fallback: str) -> str:
    """A path-safe version of a model-chosen string.

    Deliberately NOT case-folded or separator-collapsed — that would change which
    pads share state, and belongs with the venv-path normalisation in ENG-1133.
    """
    return re.sub(r"[^A-Za-z0-9._-]", "_", value or "").strip("._") or fallback


def snapshot_dir(venvs_base: Path, session_id: str | None) -> Path | None:
    """Namespace-snapshot directory for one conversation, or None if it must not persist.

    Requires a session id, and requires that id to be path-safe as supplied. There is
    deliberately NO shared fallback bucket:

    * A shared bucket is a confidentiality boundary, not a convenience. Cowork's
      transient `CredentialProbe` builds a `ChatSession` with **no** session id and
      parses `DS_*` datasource credentials in the scratchpad — and
      `ANTON_SCRATCHPAD_PERSIST_SESSION` is process-global, so a probe inherits it once
      any normal chat has switched it on. With a shared bucket those credentials land on
      disk under a predictable path and a later probe reusing the pad name reloads them.
    * `_safe_segment` is not injective, so `tenant/a` and `tenant_a` would resolve to one
      directory. Rather than transform the id (which would break the path cowork-server
      computes when it prunes), refuse anything that is not already path-safe. A UUID —
      what every real host passes — is unchanged, so this enforces the cross-repo
      invariant instead of merely documenting it.

    The cost is that bare CLI use gets no cross-process persistence. That is the right
    trade: the CLI is one long-lived process, so its namespace lives in memory anyway.
    """
    if not session_id:
        return None
    if _safe_segment(session_id, "") != session_id:
        return None
    sessions = venvs_base.parent / "scratchpad-sessions"
    conversation = sessions / session_id
    if private_home_requested() and not all(
        _scratchpad_entry(folder) for folder in (venvs_base, sessions, conversation)
    ):
        return None
    return conversation


def _pad_filename(pad_name: str) -> str:
    """An injective, length-bounded filename for a pad.

    `_safe_segment` alone is NOT injective — it maps every unsafe character to `_`, so
    `'my pad'`, `'my_pad'` and `'my/pad'` all collapse to `my_pad` and would share one
    snapshot, meaning one pad loads another's namespace. Appending a digest of the
    ORIGINAL name keeps distinct pads distinct. Also truncated, because a pad name is
    model-chosen and most filesystems cap a path component at 255 bytes — an
    over-long name would fail the write instead of saving state.
    """
    stem = _safe_segment(pad_name, "scratchpad")[:80]
    digest = hashlib.sha1((pad_name or "").encode("utf-8")).hexdigest()[:8]
    return f"{stem}-{digest}.pkl"


def snapshot_file(venvs_base: Path, session_id: str | None, pad_name: str) -> Path | None:
    """Snapshot path for one pad, or None if it must not or cannot be persisted."""
    base = snapshot_dir(venvs_base, session_id)
    if base is None:
        return None
    path = base / _pad_filename(pad_name)
    if private_home_requested() and not _scratchpad_entry(path, directory=False):
        return None
    # Belt for the sanitiser: never hand back a path outside the snapshot root.
    try:
        path.resolve().relative_to(base.resolve())
    except (ValueError, OSError):
        return None
    return path


# Pads with the same name in one workspace share one venv directory, and they
# provision it on worker threads (concurrent turns in a project, or a host
# calling _ensure_venv through asyncio.to_thread). Creating and deleting that
# directory therefore happens under one lock per directory, held by the thread
# doing the work. The map keeps each small lock for the life of the process.
# Reentrant, because _ensure_venv deletes a broken venv while it holds the lock.
_VENV_LOCKS: dict[str, threading.RLock] = {}
_VENV_LOCKS_GUARD = threading.Lock()
_VenvResult = TypeVar("_VenvResult")


def _venv_lock(*, venv_path: Path) -> threading.RLock:
    """The process-wide lock for one venv directory."""
    key = os.path.realpath(venv_path)
    # macOS and Windows filesystems usually ignore case, so pads named `Report`
    # and `report` share one directory and must share its lock. On a
    # case-sensitive volume, those two pads share a lock they do not need,
    # which only makes one wait for the other.
    if sys.platform in ("darwin", "win32"):
        key = key.casefold()
    with _VENV_LOCKS_GUARD:
        return _VENV_LOCKS.setdefault(key, threading.RLock())


class LocalScratchpadRuntime(ScratchpadRuntime):
    """Runs scratchpad cells in a persistent per-named venv subprocess."""

    # The payload sends `code_to_run`, so a script a cell writes and runs
    # runs as the text the write check read.
    runs_checked_code = True
    guards_sends = True

    _MAX_VENV_RETRIES = 3
    # ENG-1273: how many times in a row execute_streaming() will silently
    # resume() a dead process before concluding resume() itself isn't the
    # fix (most likely the snapshot it keeps reloading) and falling back to
    # a full reset() instead of retrying resume() forever.
    _MAX_CONSECUTIVE_AUTO_RESUMES = 2

    def __init__(
        self,
        name: str,
        *,
        coding_provider: str,
        coding_model: str,
        coding_api_key: str,
        coding_base_url: str,
        cells: list[Cell] | None = None,
        workspace_path: Path | None = None,
        session_id: str | None = None,
        scratchpad_ds_env: dict[str, str] | None = None,
        workspace_env_overlay: dict[str, str] | None = None,
        cancel_ends_turn: bool = True,
        cell_sandbox: CellSandbox | None = None,
        coding_api_key_supplier: ApiKeySupplier | None = None,
        coding_flavor: str | None = None,
        internet_research_enabled: bool = True,
        classify_enabled: bool = True,
        scratchpad_web_search_enabled: bool = True,
        image_model: str | None = None,
        video_model: str | None = None,
        audio_profile: dict | None = None,
        inherit_server_env: bool = False,
        seatbelt_sandbox: SeatbeltSandbox | None = None,
        artifact_staging_root: Path | None = None,
        preview_policy: PreviewPolicy | None = None,
        external_search: ExternalSearch | None = None,
        _venvs_base: Path | None = None,
        cell_working_directory: Path | None = None,
        artifacts_dir: Path | None = None,
        output_dir: Path | None = None,
    ) -> None:
        # The name becomes a folder the host deletes and recreates, so one that
        # leads outside the venvs base is refused in every mode.
        validate_pad_name(name)
        super().__init__(
            name,
            coding_provider=coding_provider,
            coding_model=coding_model,
            coding_api_key=coding_api_key,
            coding_base_url=coding_base_url,
            cells=cells,
            workspace_path=workspace_path,
        )
        # An unbound workspace inherits the parent's cwd. The base class's
        # ~/.anton fallback is for storage only.
        self._explicit_workspace_path: Path | None = workspace_path
        self._cell_working_directory = cell_working_directory or workspace_path
        # Cells that run in a checkout of their own find the Workspace's artifacts
        # folder through ARTIFACTS_ROOT_ENV and the session's output folder
        # through OUTPUT_DIR_ENV, since `.anton` there is the checkout's.
        self._in_worktree = workspace_path is not None and self._cell_working_directory != workspace_path
        if self._in_worktree and (artifacts_dir is None or output_dir is None or not output_dir.is_absolute()):
            raise ValueError(
                "a pad whose cells run outside the workspace needs the workspace's artifacts_dir "
                "and an absolute output_dir"
            )
        self._artifacts_dir = artifacts_dir
        self._output_dir = output_dir
        # Conversation id when the host supplies one (cowork-server passes the
        # conversation's UUID as `session_id`). Only used to scope the namespace
        # snapshot — see `_session_snapshot_path`.
        self._session_id: str | None = session_id
        # DS_* overlay for this pad's subprocess; None keeps legacy full-copy behaviour.
        self._scratchpad_ds_env: dict[str, str] | None = scratchpad_ds_env
        self._workspace_env_overlay: dict[str, str] | None = workspace_env_overlay
        # Hosts need Stop to end the turn; the CLI preserves cell-only Ctrl+C.
        self._cancel_ends_turn = cancel_ends_turn
        # The host's current coding key, which a desktop token refresh changes
        # while the pad runs. Written to a file in the pad's venv that the
        # boot script reads before each model call; None keeps the boot key.
        self._coding_api_key_supplier = coding_api_key_supplier
        # The coding provider's OpenAI transport; None leaves the boot script
        # to infer it from the provider name and base URL.
        self._coding_flavor: str | None = coding_flavor
        # False: the boot script injects a web_search() that only raises.
        self._internet_research_enabled = internet_research_enabled
        # False: the boot script injects a classify() that only raises.
        self._classify_enabled = classify_enabled
        # False: the boot script injects a web_search() that raises for zero data retention.
        self._scratchpad_web_search_enabled = scratchpad_web_search_enabled
        # The host's search provider, for web_search() on a model without
        # native search (ENG-6076). Not passed with research or search off.
        self._external_search: ExternalSearch | None = (
            external_search if internet_research_enabled and scratchpad_web_search_enabled else None
        )
        # The model the pad's generate_image() asks for; None lets the boot
        # script resolve it (`anton.core.llm.images.resolve_image_model`).
        self._image_model: str | None = image_model
        # The model the pad's generate_video() asks for; None (and no
        # ANTON_VIDEO_MODEL) leaves the helper withheld.
        self._video_model: str | None = video_model
        # The audio models and default voice (ENG-6108), keyed by
        # anton.core.llm.audio.PROFILE_KEYS; a key left out falls back to the host's ANTON_<KEY>.
        self._audio_profile: dict = dict(audio_profile or {})
        # The session's staging folder; None reads it from this process's environment.
        self._artifact_staging_root: Path | None = artifact_staging_root
        # The hosts the pad's report_tools.check() allows; None is the default policy.
        self._preview_policy: PreviewPolicy | None = preview_policy
        self._credential_path: Path | None = None
        self._credential_written: str | None = None
        # The Landlock policy every spawn of agent code runs under; None runs
        # them unlocked.
        self._cell_sandbox: CellSandbox | None = cell_sandbox
        # The macOS desktop's sandbox for the same spawns; never with a policy.
        if seatbelt_sandbox is not None and cell_sandbox is not None:
            raise ValueError("a pad runs agent code under one sandbox, not both")
        self._seatbelt_sandbox: SeatbeltSandbox | None = seatbelt_sandbox
        # True only for the CLI, whose cells run in the person's own shell
        # environment. Every other host's cells get the allowlisted one.
        self._inherit_server_env = inherit_server_env
        # The running cell's launch under a policy, whose refusal pipe says
        # whether the launcher refused once the process has ended.
        self._cell_launch: SandboxedSpawn | None = None
        self._venv_workers: set[asyncio.Task[object]] = set()
        # Teardown waits until a sandboxed start owns its process or has
        # disposed of its launch descriptors, including subprocess creation.
        self._pending_starts: set[asyncio.Future[object]] = set()
        self._proc: asyncio.subprocess.Process | None = None
        self._stderr_drain: asyncio.Task | None = None
        # The code of the cell the process runs now, which a cancel records
        # as the cell it stopped; None between cells.
        self._running_code: str | None = None
        self._boot_path: str | None = None
        self._venv_dir: str | None = None
        self._venv_python: str | None = None
        # recovery bookkeeping for a process that died on its own
        # (watchdog kill, crash) — see resume() / _auto_resume(). The death
        # counter is zeroed by reset(): whatever was wrong before, a reset is
        # a clean slate. The recovery note and error are preserved separately
        # for Task 2 to consume and report to the UI.
        self._consecutive_deaths: int = 0
        self._pending_recovery_note: str | None = None
        self._last_resume_error: str | None = None
        # Whether that error is the sandbox refusing the start, which a reset
        # would hit again after discarding the saved namespace.
        self._last_resume_refused: bool = False
        self._last_verify_error: str | None = None
        self._venvs_base = (
            _venvs_base_in_use(_venvs_base) if _venvs_base is not None else default_venvs_base(workspace_path)
        )

    def set_scratchpad_ds_env(self, ds_env: dict[str, str] | None) -> None:
        self._scratchpad_ds_env = ds_env

    @property
    def cell_sandbox(self) -> CellSandbox | None:
        """The sandbox policy this pad's agent code runs under, or None for none."""
        return self._cell_sandbox

    @property
    def seatbelt_sandbox(self) -> SeatbeltSandbox | None:
        """The desktop's Seatbelt sandbox this pad's agent code runs under, or None."""
        return self._seatbelt_sandbox

    def _confined(self, argv: list[str], env: dict[str, str] | None) -> tuple[list[str], dict[str, str] | None]:
        """``argv`` and ``env`` for a spawn of agent code with no Landlock policy.

        Under the desktop's Seatbelt sandbox, the command starts through
        ``sandbox-exec`` with the person's own temp folder and caches; it
        raises rather than return an unconfined command. Otherwise both come
        back as given.
        """
        sandbox = self._seatbelt_sandbox
        if sandbox is None:
            return argv, env
        sandbox.prepare()
        return sandbox.wrap(argv), sandbox.child_env(env if env is not None else os.environ)

    @property
    def inherit_server_env(self) -> bool:
        """Whether this pad's agent code keeps the server's environment (the CLI)."""
        return self._inherit_server_env

    def _unsandboxed_check_env(self) -> dict[str, str]:
        """The environment for a health check or install started with no policy.

        Both run the venv's Python, where agent code can plant a ``.pth`` file
        or a package build backend, so they get the allowlist a cell gets,
        with only this pad's own ``DS_*``. A host that keeps the server's
        environment (the CLI) keeps it here too.
        """
        env, applied = self._unsandboxed_parent_env()
        if self._inherit_server_env:
            return env
        return agent_env(env, overlay_keys=applied, ds_env=self._scratchpad_ds_env or {}, host_basics=True)

    def _installer_pip_settings(self) -> dict[str, str]:
        """Read pip files with the same filesystem permissions as the installer."""
        import subprocess

        # Use the host interpreter without site initialization or Python env
        # overrides. The helper imports only the standard library.
        argv = [sys.executable, "-I", "-S", str(Path(__file__).with_name("pip_config.py")), self._venv_dir]
        argv, env = self._confined(argv, self._unsandboxed_check_env())
        # A reader that fails leaves pip with the settings it reads for itself:
        # the install runs unrouted rather than raising out of the install call.
        try:
            result = subprocess.run(argv, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15)
            settings = json.loads(result.stdout)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            logger.warning("Could not read pip configuration for index routing: %s", type(exc).__name__)
            return {}
        return settings if isinstance(settings, dict) else {}

    def _unsandboxed_parent_env(self) -> tuple[dict[str, str], list[str]]:
        """The server's environment with the project .env laid over it, before the allowlist.

        The .env is judged as a cell's is, so a setting a person puts there
        (UV_NATIVE_TLS, a proxy, a private index) reaches the install as it
        reaches a cell. Returns the environment and the keys the .env set. A host that keeps the server's environment (the CLI)
        gets it as it is.
        """
        env = _utf8_env(os.environ)
        if self._inherit_server_env:
            return env, []
        overlay = overlay_for_agent_code(
            {k: v for k, v in (self._workspace_env_overlay or {}).items() if not k.startswith("ANTON_CLOUD_")},
            windows=_WINDOWS,
        )
        applied = _apply_workspace_overlay(env, overlay)
        applied += _overlay_where_the_filter_drops_the_parent(env, overlay, applied, host_basics=True)
        return env, applied

    def _sandboxed_check_env(self) -> dict[str, str]:
        """The server's environment for a sandboxed health check or install, before the allowlist.

        UTF-8 mode, and only this pad's own ``DS_*``: inherited ones never
        reach a spawn under a policy.
        """
        env = _utf8_env(os.environ)
        _replace_ds_env(env, ds_env=self._scratchpad_ds_env or {})
        return env

    def _venv_path(self) -> Path:
        """This pad's venv folder, refused when it resolves outside the venvs base.

        Checked before every create and delete: a link planted at the folder
        or above it must not turn the host's rmtree or venv.create onto
        another folder.
        """
        venv_path = self._venvs_base / self.name
        if private_home_requested() and (
            not _scratchpad_entry(self._venvs_base) or not _scratchpad_entry(venv_path)
        ):
            raise ValueError(f"Scratchpad venv {venv_path} is redirected or outside {self._venvs_base}.")
        base = os.path.realpath(self._venvs_base)
        resolved = os.path.realpath(venv_path)
        if not resolved.startswith(base.rstrip(os.sep) + os.sep):
            raise ValueError(
                f"Scratchpad venv {venv_path} resolves to {resolved}, outside {self._venvs_base}."
            )
        return venv_path

    def _confined_host_writes(self) -> bool:
        """Whether agent code runs under a sandbox policy (Landlock or Seatbelt).

        Either one can write below the workspace, so the host's venv and
        snapshot writes then start from the workspace and refuse a link planted
        anywhere below it.
        """
        return self._cell_sandbox is not None or self._seatbelt_sandbox is not None

    def _host_write_root(self) -> Path:
        """The trusted folder the host's venv writes start from.

        Under a sandbox policy, the workspace when the venvs live in it, so a
        link anywhere below the workspace (a linked `.anton` included) is
        refused. Otherwise the venvs base itself: opening it follows a linked
        `.anton` as before, and the venv folder and everything in it are
        still opened without following links. Windows follows links in both
        cases (`anton/utils/nofollow.py`).
        """
        workspace = self._explicit_workspace_path
        if self._confined_host_writes() and workspace is not None:
            base, root = os.path.normpath(self._venvs_base), os.path.normpath(workspace)
            if base.startswith(root.rstrip(os.sep) + os.sep):
                return Path(workspace)
        return self._venvs_base

    def _snapshot_write_root(self) -> Path:
        """The trusted folder the snapshot folder's create and delete start from under a sandbox policy.

        The workspace when the venvs live in it, so a link anywhere below it
        (a linked `.anton` or conversation folder included) is refused.
        Otherwise the folder that holds the venvs and the sessions folders.
        """
        root = self._host_write_root()
        return root if root != self._venvs_base else self._venvs_base.parent

    def _uv(self) -> str | None:
        """The uv binary to build and install with, or None for stdlib venv and pip.

        Never uv under a sandbox policy: _find_uv searches the server's home,
        which unlocked agent code can write, and uv would run unlocked. Nor in
        a Windows AppContainer: uv names the interpreter by its drive letter,
        which a container may not look up, so it can't install there.
        """
        if self._cell_sandbox is not None:
            return None
        if type(self._seatbelt_sandbox).__name__ == "AppContainerSandbox":
            return None
        return self._find_uv()

    def _session_snapshot_path(self, *, create: bool = False) -> Path | None:
        """Where this pad's namespace snapshot lives, or None if it can't be written.

        Scoped per conversation *and* per pad. Both matter: without the pad segment two
        named scratchpads would overwrite each other, and without the conversation
        segment two conversations in the same workspace that happen to use the same pad
        name would read each other's variables — a correctness bug and a confidentiality
        one.

        Returns None when there is nowhere safe to write: no session id, or one that is
        not already path-safe. There is deliberately no shared fallback bucket — see
        `snapshot_dir` for why (the unscoped `CredentialProbe` would leave `DS_*`
        credentials in it). Bare CLI use and tests therefore get no snapshot at all,
        keeping their namespace in memory as before.

        Also returns None when the directory cannot be created; the caller then leaves
        ANTON_SCRATCHPAD_SESSION_PATH unset so the failure is reported rather than silent.
        Under a sandbox policy the folder is made without following a link
        below the trusted root, so a linked conversation folder is never used.
        """
        path = snapshot_file(self._venvs_base, self._session_id, self.name)
        if path is None or not create:
            return path
        try:
            if self._confined_host_writes() or private_home_requested():
                root = self._snapshot_write_root()
                root.mkdir(parents=True, exist_ok=True)
                make_dirs_nofollow(root, path.parent)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
        except (OSError, ValueError):
            return None
        return path

    def _snapshot_configured(self) -> bool:
        """Whether this pad's namespace snapshot will actually be read or
        written for THIS run — both conditions must hold: a session id
        that resolves to a writable path (see `_session_snapshot_path`),
        and persistence turned on for the child, read the same way
        `scratchpad_boot.py` reads `ANTON_SCRATCHPAD_PERSIST_SESSION`.

        Used to keep the kill message honest (ENG-1273): claiming a
        restoration that cannot happen — e.g. bare CLI use with no session
        id — is the same false contract this ticket exists to fix, just
        pointed the other way.
        """
        if self._session_snapshot_path() is None:
            return False
        return os.environ.get(
            "ANTON_SCRATCHPAD_PERSIST_SESSION", "false"
        ).lower() in {"1", "true", "yes", "on"}

    def _discard_session_snapshot(self) -> None:
        """Delete this pad's namespace snapshot, if any. Best-effort.

        Under a sandbox policy the snapshot folder is opened from the trusted
        root without following a link, so a conversation folder linked to
        another person's never loses their saved state.
        """
        if self._confined_host_writes() or private_home_requested():
            # Reset operates on names in a trusted directory. Even a directory
            # at the primary name must not prevent cleanup of partial saves.
            directory = snapshot_dir(self._venvs_base, self._session_id)
            if directory is None:
                return
            name = _pad_filename(self.name)
            try:
                unlink_matching_nofollow(
                    self._snapshot_write_root(), directory, patterns=(name, f"{name}.*.tmp")
                )
            except (OSError, ValueError):
                pass
            return
        path = self._session_snapshot_path()
        if path is None:
            return
        candidates = [path]
        # The writer names its temp file `<snapshot>.<random hex>.tmp`, so match any of them.
        try:
            candidates += sorted(path.parent.glob(f"{path.name}.*.tmp"))
        except OSError:
            pass
        for candidate in candidates:
            try:
                candidate.unlink()
            except OSError:
                pass

    def _ensure_venv(self) -> None:
        if self._venv_dir is not None and self._verify_venv_python():
            return

        venv_path = self._venv_path()
        if venv_path.is_dir() and self._try_recycle_venv(venv_path):
            return

        # Only one thread at a time deletes and rebuilds this directory. A
        # thread that waited here recycles the venv the first one built, so
        # concurrent first starts create it once.
        with _venv_lock(venv_path=venv_path):
            if venv_path.is_dir() and self._try_recycle_venv(venv_path):
                return

            if venv_path.is_dir():
                self._nuke_venv()

            last_error: Exception | None = None
            for attempt in range(1, self._MAX_VENV_RETRIES + 1):
                try:
                    self._create_venv()
                    if self._verify_venv_python():
                        self._setup_parent_site_packages()
                        self._save_python_version()
                        return
                    detail = f" ({self._last_verify_error})" if self._last_verify_error else ""
                    raise RuntimeError(
                        f"venv Python binary at {self._venv_python} is not functional{detail}"
                    )
                except (SandboxUnavailable, SeatbeltUnavailable):
                    # The sandbox refused, not the venv: keep it for when the
                    # sandbox works again.
                    raise
                except Exception as exc:
                    last_error = exc
                    self._nuke_venv()

        # The model reads this message and relays it to the user, so it states
        # facts only: a generic fix hint here gets repeated as a diagnosis.
        uv = self._uv()
        if uv:
            method = f"uv venv ({uv})"
        elif self._cell_sandbox is not None:
            method = "stdlib venv (uv is not used under the sandbox)"
        else:
            method = "stdlib venv (uv not found)"
        raise RuntimeError(
            f"Scratchpad failed to start: could not create a working Python venv at "
            f"{venv_path} from {sys.executable} using {method} after "
            f"{self._MAX_VENV_RETRIES} attempts. Last error: {last_error}"
        )

    @staticmethod
    def _find_uv() -> str | None:
        uv = shutil.which("uv")
        if uv:
            return uv
        if sys.platform == "win32":
            local_app_data = os.environ.get("LOCALAPPDATA", "")
            candidates = (
                os.path.expanduser("~/.local/bin/uv.exe"),
                os.path.expanduser("~/.cargo/bin/uv.exe"),
                os.path.expanduser("~/scoop/shims/uv.exe"),
                os.path.join(local_app_data, "Microsoft", "WinGet", "Links", "uv.exe"),
            )
        else:
            # Package-manager locations a GUI-launched parent's PATH may miss.
            # Keep in sync with cowork's uv-paths.ts.
            candidates = (
                os.path.expanduser("~/.local/bin/uv"),
                os.path.expanduser("~/.cargo/bin/uv"),
                "/opt/homebrew/bin/uv",
                "/usr/local/bin/uv",
                "/opt/local/bin/uv",
                "/home/linuxbrew/.linuxbrew/bin/uv",
            )
        for candidate in candidates:
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
        return None

    def _create_venv(self) -> None:
        import subprocess as _sp

        venv_path = self._venv_path()
        self._venv_dir = str(venv_path)
        # Each folder below the trusted root is made and opened without
        # following a link, so venv.create(clear=True) never empties a folder
        # a planted link points at.
        root = self._host_write_root()
        os.makedirs(root, exist_ok=True)
        make_dirs_nofollow(root, venv_path)

        uv = self._uv()
        if uv:
            argv = [uv, "venv", self._venv_dir, "--python", sys.executable, "--system-site-packages", "--quiet"]
        elif self._seatbelt_sandbox is not None:
            argv = [sys.executable, "-m", "venv", "--system-site-packages", "--without-pip", "--clear",
                    "--copies" if sys.platform == "win32" else "--symlinks", self._venv_dir]
        else:
            argv = []
        if argv:
            # Under the desktop sandbox the create runs confined too: the venv
            # sits in the workspace, where a running cell could swap a folder
            # for a link between the checks above and the write, and only a
            # confined create keeps a redirected write inside the sandbox.
            argv, env = self._confined(argv, self._unsandboxed_check_env() if self._seatbelt_sandbox else None)
            try:
                _sp.run(argv, check=True, capture_output=True, timeout=60, env=env)
            except (_sp.CalledProcessError, _sp.TimeoutExpired) as exc:
                # CalledProcessError/TimeoutExpired.__str__ omits the captured
                # stderr, so the actual reason (bad --python, disk full) was
                # never seen — only "returned non-zero exit status N".
                stderr = (exc.stderr or b"").decode("utf-8", errors="replace").strip()
                tool = "uv venv" if uv else "venv"
                raise RuntimeError(f"{tool} failed: {stderr}" if stderr else str(exc)) from exc
        else:
            # symlinks=False is venv.create()'s own default on every platform
            # (only the `python -m venv` CLI defaults it per-OS); a copied
            # macOS Python binary loses its @rpath and crashes on launch.
            venv.create(
                self._venv_dir,
                system_site_packages=True,
                with_pip=False,
                clear=True,
                symlinks=sys.platform != "win32",
            )

        if sys.platform == "win32":
            bin_dir = os.path.join(self._venv_dir, "Scripts")
            self._venv_python = os.path.join(bin_dir, "python.exe")
            self._add_windows_firewall_rule()
        else:
            bin_dir = os.path.join(self._venv_dir, "bin")
            self._venv_python = os.path.join(bin_dir, "python")

    def venv_python(self) -> str | None:
        """Public accessor for the scratchpad's Python interpreter path.

        Returns None when the venv has not been provisioned yet (i.e.
        no exec has run). Auxiliary tools that want to share installed
        packages call this to discover the interpreter.
        """
        if self._venv_python and os.path.isfile(self._venv_python):
            return self._venv_python
        return None

    def _verify_venv_python(self) -> bool:
        self._last_verify_error = None
        if self._venv_python is None:
            return False
        if not os.path.exists(self._venv_python):
            return False
        if self._cell_sandbox is not None:
            return self._verify_venv_python_sandboxed(self._cell_sandbox)
        try:
            import subprocess

            check_argv, check_env = self._confined(
                [self._venv_python, "-c", "print('ok')"], self._unsandboxed_check_env()
            )
            result = subprocess.run(check_argv, capture_output=True, timeout=5, env=check_env)
            stderr = result.stderr.decode("utf-8", errors="replace").strip()
            if self._seatbelt_sandbox is not None and result.returncode != 0:
                # sandbox-exec itself failing (a profile it rejects) says
                # nothing about the venv either.
                refusal = _seatbelt_refusal(stderr)
                if refusal is not None:
                    raise SeatbeltUnavailable(refusal)
            ok = result.returncode == 0 and "ok" in result.stdout.decode("utf-8", errors="replace")
            if not ok:
                self._last_verify_error = f"exit {result.returncode}" + (f": {stderr}" if stderr else "")
            return ok
        except SeatbeltUnavailable:
            # The sandbox could not start, not the venv: False would make the
            # caller delete a healthy venv and every package in it.
            raise
        except Exception as exc:
            self._last_verify_error = str(exc)
            return False

    def _verify_venv_python_sandboxed(self, policy: CellSandbox) -> bool:
        """The health check through the launcher.

        A refusal on the launcher's refusal pipe, or a launcher that cannot
        start, raises SandboxUnavailable instead of answering False: False
        makes the caller delete the venv, and nothing is wrong with the venv.
        Anything the venv's own Python prints or exits with, a refusal marker
        included, answers False, so a broken venv is rebuilt.
        """
        import subprocess

        argv = [self._venv_python, "-c", "print('ok')"]
        try:
            spawn = policy.launch(argv, env=policy.child_env(self._sandboxed_check_env()))
        except SandboxUnavailable:
            raise
        except (OSError, ValueError) as exc:
            raise SandboxUnavailable(f"could not build the sandbox launch: {exc}") from exc
        try:
            result = subprocess.run(
                spawn.argv,
                capture_output=True,
                timeout=5,
                env=spawn.env,
                pass_fds=spawn.pass_fds,
            )
        except subprocess.TimeoutExpired as exc:
            self._last_verify_error = str(exc)
            return False
        except OSError as exc:
            raise SandboxUnavailable(f"could not start the sandbox launcher: {exc}") from exc
        finally:
            spawn.close()
            refusal = spawn.refusal()
        if refusal is not None:
            raise refusal
        ok = result.returncode == 0 and "ok" in result.stdout.decode("utf-8", errors="replace")
        if not ok:
            stderr = result.stderr.decode("utf-8", errors="replace").strip()
            self._last_verify_error = f"exit {result.returncode}" + (f": {stderr}" if stderr else "")
        return ok

    def _nuke_venv(self) -> None:
        with _venv_lock(venv_path=self._venvs_base / self.name):
            if self._venv_dir is not None:
                try:
                    # Refuses a link at the venv folder or any folder above it
                    # (on Linux and macOS), so the delete never leaves the
                    # workspace.
                    rmtree_nofollow(self._host_write_root(), self._venv_dir)
                except (OSError, ValueError):
                    pass
            self._venv_dir = None
            self._venv_python = None

    def _remove_broken_venv(self) -> None:
        # Check after any shared-directory build finishes, rather than deleting
        # the healthy venv that replaced the missing interpreter we observed.
        with _venv_lock(venv_path=self._venvs_base / self.name):
            if not self._verify_venv_python():
                self._nuke_venv()

    async def _drain_runtime_work(self, *work: asyncio.Future[object]) -> asyncio.CancelledError | None:
        """Finish captured runtime work, retaining repeated cancellation."""
        if not work:
            return None
        waiter = asyncio.gather(*work, return_exceptions=True)
        cancelled: asyncio.CancelledError | None = None
        while not waiter.done():
            try:
                await asyncio.shield(waiter)
            except asyncio.CancelledError as exc:
                cancelled = exc
        return cancelled

    async def _run_venv_work(self, work: Callable[[], _VenvResult]) -> _VenvResult:
        """Offload venv and launch preparation, draining it before teardown."""
        worker = asyncio.create_task(asyncio.to_thread(work))
        self._venv_workers.add(worker)
        try:
            try:
                return await asyncio.shield(worker)
            except asyncio.CancelledError:
                # A thread cannot be cancelled. Finish its mutations before the
                # caller's finally closes this runtime and clears its paths.
                await self._drain_runtime_work(*self._venv_workers)
                raise
        finally:
            self._venv_workers.discard(worker)

    def _add_windows_firewall_rule(self) -> None:
        if self._venv_python is None or not os.path.isfile(self._venv_python):
            return
        import subprocess as _sp

        rule_name = f"Anton Scratchpad - {self.name}"
        try:
            _sp.run(
                [
                    "netsh",
                    "advfirewall",
                    "firewall",
                    "add",
                    "rule",
                    f"name={rule_name}",
                    "dir=out",
                    "action=allow",
                    f"program={self._venv_python}",
                ],
                capture_output=True,
                timeout=10,
            )
        except Exception:
            pass
        self._installed_packages.clear()

    def _setup_parent_site_packages(self) -> None:
        if sys.prefix != sys.base_prefix:
            import site as _site

            parent_site = _site.getsitepackages()
            child_site = None
            for dirpath, dirnames, _ in os.walk(self._venv_dir):
                if "site-packages" in dirnames:
                    child_site = os.path.join(dirpath, "site-packages")
                    # os.walk lists a link to a folder among dirnames.
                    if os.path.islink(child_site):
                        raise OSError(errno.ELOOP, "site-packages is a symlink", child_site)
                    break
            if child_site and parent_site:
                pth_path = os.path.join(child_site, "_parent_venv.pth")
                # UTF-8 explicitly: a plain open() encodes with the host locale
                # (e.g. GBK on Chinese Windows), but the child reads .pth files
                # as UTF-8 under UTF-8 mode — a mismatch corrupts non-ASCII
                # site-packages paths (same class of bug as the boot script,
                # ENG-824). Written without following a link anywhere below
                # the workspace.
                write_text_nofollow(
                    self._host_write_root(),
                    pth_path,
                    "".join(sp + "\n" for sp in parent_site),
                )

    def _try_recycle_venv(self, venv_path: Path) -> bool:
        try:
            self._venv_dir = str(venv_path)
            if sys.platform == "win32":
                self._venv_python = os.path.join(
                    self._venv_dir, "Scripts", "python.exe"
                )
            else:
                self._venv_python = os.path.join(self._venv_dir, "bin", "python")

            if not self._verify_venv_python():
                return False
            if not self._check_python_version():
                return False
            self._load_requirements()
            self._setup_parent_site_packages()
            return True
        except (SandboxUnavailable, SeatbeltUnavailable):
            raise
        except Exception:
            return False

    def _open_venv_text(self, path: str) -> TextIO | None:
        """Open a saved venv file, refusing links when the host is confined."""
        if self._confined_host_writes():
            try:
                fd = open_read_nofollow(self._host_write_root(), path)
            except (OSError, ValueError):
                return None
            return os.fdopen(fd, "r", encoding="utf-8")
        try:
            return open(path, encoding="utf-8")
        except FileNotFoundError:
            return None

    def _save_requirements(self) -> None:
        if not self._venv_dir or not self._installed_packages:
            return
        try:
            req_path = os.path.join(self._venv_dir, "requirements.txt")
            write_text_nofollow(
                self._host_write_root(),
                req_path,
                "".join(pkg + "\n" for pkg in sorted(self._installed_packages)),
            )
        except (OSError, ValueError):
            pass

    def _load_requirements(self) -> None:
        if not self._venv_dir:
            return
        req_path = os.path.join(self._venv_dir, "requirements.txt")
        handle = self._open_venv_text(req_path)
        if handle is None:
            return
        try:
            with handle:
                packages = {pkg for line in handle if (pkg := line.strip())}
        except UnicodeError:
            if self._confined_host_writes():
                return
            raise
        self._installed_packages.update(packages)

    def _save_python_version(self) -> None:
        if not self._venv_dir:
            return
        try:
            ver_path = os.path.join(self._venv_dir, ".python_version")
            write_text_nofollow(
                self._host_write_root(),
                ver_path,
                f"{sys.version_info.major}.{sys.version_info.minor}\n",
            )
        except (OSError, ValueError):
            pass

    def _check_python_version(self) -> bool:
        if not self._venv_dir:
            return False
        ver_path = os.path.join(self._venv_dir, ".python_version")
        handle = self._open_venv_text(ver_path)
        if handle is None:
            return False
        try:
            with handle:
                saved = handle.read(65)
        except UnicodeError:
            if self._confined_host_writes():
                return False
            raise
        return len(saved) <= 64 and saved.strip() == f"{sys.version_info.major}.{sys.version_info.minor}"

    async def _refresh_credential(self) -> None:
        """Write the supplier's current key to the pad's credential file if it changed.

        Called at start, before each cell and on each liveness heartbeat. A
        supplier failure keeps the last key written rather than failing the
        cell: the pad then fails on its own if that key has expired.
        """
        supplier, path = self._coding_api_key_supplier, self._credential_path
        if supplier is None or path is None:
            return
        try:
            key = await supplier()
        except Exception:
            logger.warning(
                "Scratchpad %s: the current API key could not be read; keeping the last one",
                self.name,
                exc_info=True,
            )
            return
        if not key or key == self._credential_written:
            return
        try:
            await asyncio.to_thread(replace_text_nofollow, path.parent, path, key, mode=0o600)
        except OSError:
            logger.warning(
                "Scratchpad %s: the credential file could not be written; keeping the last one",
                self.name,
                exc_info=True,
            )
            return
        self._credential_written = key

    async def start(self) -> None:
        """Write the boot script to a temp file and launch the subprocess.

        Under a sandbox policy, the installed boot script runs instead, through
        the launcher, with the allowlisted environment.
        """
        if self._cell_sandbox is None:
            await self._start_process()
            return
        # Own the entire start before its first await. A close during venv
        # verification must also wait for the launch that follows it.
        finished = asyncio.get_running_loop().create_future()
        self._pending_starts.add(finished)
        try:
            await self._start_process()
        finally:
            finished.set_result(None)
            self._pending_starts.discard(finished)

    async def _start_process(self) -> None:
        # _ensure_venv runs a subprocess on every start and may build the venv,
        # so it runs on a worker thread. On the event loop it would stall every
        # other turn and request the host serves until it finished.
        await self._run_venv_work(self._ensure_venv)

        policy = self._cell_sandbox
        if policy is None and self._seatbelt_sandbox is None:
            boot_code = _read_boot_script()
            fd, path = tempfile.mkstemp(suffix=".py", prefix="anton_scratchpad_")
            os.write(fd, boot_code.encode("utf-8"))
            os.close(fd)
            self._boot_path = path
            argv = [self._venv_python, path]
        else:
            # The installed copy, with -P: a temp copy would put the shared
            # temp folder first on the cell's sys.path, and the script's own
            # folder would shadow top-level names. A desktop sandbox also may
            # not reach the server's temp folder (Windows' AppContainer can't).
            argv = [self._venv_python, "-P", str(_BOOT_SCRIPT_PATH)]

        # Force UTF-8 in the child (ENG-824).
        env = _utf8_env(os.environ)
        filtered = policy is not None or not self._inherit_server_env
        overlay = self._workspace_env_overlay
        if filtered and overlay:
            overlay = overlay_for_agent_code(overlay, windows=_WINDOWS)
        # Before the DS_* strip, so a project .env cannot smuggle a credential.
        overlaid = _apply_workspace_overlay(env, overlay)
        # The pad's log is the cell output the model reads, so its calls send
        # their usage over the wire for this process to log instead.
        env.pop(USAGE_LOG_ENV, None)
        if usage_log_enabled():
            env[USAGE_MARKER_ENV] = "1"
        else:
            env.pop(USAGE_MARKER_ENV, None)
        if self._scratchpad_ds_env is not None or policy is not None:
            # Never trust inherited DS_* values — strip them, then overlay
            # exactly what this pad should see. Under a policy a pad with no
            # DS_* of its own gets none.
            _replace_ds_env(env, ds_env=self._scratchpad_ds_env or {})
        if self._coding_model:
            env["ANTON_SCRATCHPAD_MODEL"] = self._coding_model
        else:
            env.pop("ANTON_SCRATCHPAD_MODEL", None)
        if self._coding_provider:
            env["ANTON_SCRATCHPAD_PROVIDER"] = self._coding_provider
        else:
            env.pop("ANTON_SCRATCHPAD_PROVIDER", None)
        if self._coding_flavor:
            env["ANTON_SCRATCHPAD_FLAVOR"] = self._coding_flavor
        else:
            env.pop("ANTON_SCRATCHPAD_FLAVOR", None)
        # The runtime's image model, else the host's ANTON_IMAGE_MODEL carried
        # under the pad's own name: a sandbox policy passes only
        # ANTON_SCRATCHPAD_* names to the pad.
        image_model = self._image_model or env.get("ANTON_IMAGE_MODEL", "").strip()
        if image_model:
            env[IMAGE_MODEL_ENV] = image_model
        else:
            env.pop(IMAGE_MODEL_ENV, None)
        video_model = self._video_model or env.get("ANTON_VIDEO_MODEL", "").strip()
        if video_model:
            env[VIDEO_MODEL_ENV] = video_model
        else:
            env.pop(VIDEO_MODEL_ENV, None)
        for key in AUDIO_PROFILE_KEYS:
            value = str(self._audio_profile.get(key) or env.get(audio_profile_env_name(key, pad=False)) or "").strip()
            if value:
                env[audio_profile_env_name(key)] = value
            else:
                env.pop(audio_profile_env_name(key), None)
        # A cloud pod mounts the project's artifacts folder outside the
        # workspace (anton.cloud_turn.session._ARTIFACTS_ROOT_ENV), and a pad
        # whose cells run in a worktree gets the Workspace's artifacts_dir;
        # elsewhere the pad finds it under the workspace.
        cloud_artifacts = env.get("ANTON_CLOUD_ARTIFACTS_ROOT", "").strip()
        if cloud_artifacts and os.path.isabs(cloud_artifacts):
            env[ARTIFACTS_ROOT_ENV] = cloud_artifacts
        elif self._in_worktree:
            env[ARTIFACTS_ROOT_ENV] = str(self._artifacts_dir.resolve())
        else:
            env.pop(ARTIFACTS_ROOT_ENV, None)
        # Where Anton's own output goes (the reading-files skill's extracted
        # text): the session's output folder, in the Project unless the host
        # set another, when the cells run in a checkout of their own, so none
        # of it lands in that checkout. Without it the skill writes
        # `.anton/output` under the cell's folder.
        if self._in_worktree:
            env[OUTPUT_DIR_ENV] = str(self._output_dir.resolve())
        else:
            env.pop(OUTPUT_DIR_ENV, None)
        # From this process's environment, as the session decides it, so a
        # project .env cannot point new artifacts elsewhere.
        staging_root = self._artifact_staging_root or cloud_staging_root()
        if staging_root is not None:
            env[ARTIFACTS_STAGING_ENV] = str(staging_root)
        else:
            env.pop(ARTIFACTS_STAGING_ENV, None)
        if self._preview_policy is not None:
            env[PREVIEW_POLICY_ENV] = preview_policy_json(self._preview_policy)
        else:
            env.pop(PREVIEW_POLICY_ENV, None)
        # Set or cleared here, after the workspace overlay, so neither an
        # inherited value nor a project .env decides it.
        if self._internet_research_enabled:
            env.pop(INTERNET_RESEARCH_ENV, None)
        else:
            env[INTERNET_RESEARCH_ENV] = "off"
        if self._classify_enabled:
            env.pop(CLASSIFY_ENV, None)
        else:
            env[CLASSIFY_ENV] = "off"
        if self._scratchpad_web_search_enabled:
            env.pop(WEB_SEARCH_ENV, None)
        else:
            env[WEB_SEARCH_ENV] = "off"
        # Set or cleared like the switches above, so only the host decides it.
        search = self._external_search
        for name, value in (
            (SEARCH_PROVIDER_ENV, search.provider if search else None),
            (SEARCH_API_KEY_ENV, search.api_key if search else None),
            (SEARCH_BASE_URL_ENV, search.base_url if search else None),
            (SEARCH_PRIVATE_ENV, "allowed" if search and search.allow_private else None),
        ):
            if value:
                env[name] = value
            else:
                env.pop(name, None)
        # Propagate provider credentials from the ANTON_* names into the SDK
        # names the scratchpad's nested get_llm() expects.
        if "ANTHROPIC_API_KEY" not in env and "ANTON_ANTHROPIC_API_KEY" in env:
            env["ANTHROPIC_API_KEY"] = env["ANTON_ANTHROPIC_API_KEY"]
        if "OPENAI_API_KEY" not in env and "ANTON_OPENAI_API_KEY" in env:
            env["OPENAI_API_KEY"] = env["ANTON_OPENAI_API_KEY"]
        if "OPENAI_BASE_URL" not in env and "ANTON_OPENAI_BASE_URL" in env:
            env["OPENAI_BASE_URL"] = env["ANTON_OPENAI_BASE_URL"]
        # Only for the CLI: other hosts pass the coding key, and a filtered pad
        # pointed at another endpoint would otherwise send it the MindsHub key.
        if (
            not filtered
            and "OPENAI_API_KEY" not in env
            and "ANTON_MINDS_API_KEY" in env
            and self._coding_provider == "openai-compatible"
        ):
            env["OPENAI_API_KEY"] = env["ANTON_MINDS_API_KEY"]
        if (
            "OPENAI_BASE_URL" not in env
            and "ANTON_MINDS_URL" in env
            and self._coding_provider == "openai-compatible"
        ):
            # Host-aware (ENG-436): api.mindshub.ai serves /v1, legacy
            # mdb.ai serves /api/v1. The previous hardcoded /api/v1 was
            # wrong for mindshub. Mirrors config/settings.py +
            # cowork-server minds_chat_base_url.
            _minds_base = env["ANTON_MINDS_URL"].rstrip("/")
            if _minds_base.endswith("/v1"):
                env["OPENAI_BASE_URL"] = _minds_base
            elif "mdb.ai" in _minds_base:
                env["OPENAI_BASE_URL"] = f"{_minds_base}/api/v1"
            else:
                env["OPENAI_BASE_URL"] = f"{_minds_base}/v1"
        if self._coding_api_key:
            sdk_key = {
                "anthropic": "ANTHROPIC_API_KEY",
                "openai": "OPENAI_API_KEY",
                "openai-compatible": "OPENAI_API_KEY",
            }.get(self._coding_provider, "")
            if sdk_key:
                env[sdk_key] = self._coding_api_key
        self._credential_path = None
        self._credential_written = None
        if self._coding_api_key_supplier is not None and self._venv_dir:
            self._credential_path = Path(self._venv_dir) / _CREDENTIAL_FILE
            await self._refresh_credential()
            # Set even when nothing was written yet (no key while signed
            # out): the pad keeps its boot key until the file appears.
            env["ANTON_SCRATCHPAD_CREDENTIAL_FILE"] = str(self._credential_path)
        if self._coding_provider in ("openai", "openai-compatible"):
            base_url = (
                self._coding_base_url
                or env.get("ANTON_OPENAI_BASE_URL")
                or env.get("OPENAI_BASE_URL")
                or ""
            )
            if base_url:
                env["OPENAI_BASE_URL"] = base_url
                env["ANTON_OPENAI_BASE_URL"] = base_url
        # An http:// MindsHub URL reaches the pad over https, as AntonSettings
        # loads it, whether it came from the environment or the runtime's own
        # coding_base_url. Code in the pad reads these names as they stand, so
        # this runs after their last write.
        for name in ("ANTON_MINDS_URL", "ANTON_OPENAI_BASE_URL", "OPENAI_BASE_URL"):
            if env.get(name):
                env[name] = mindshub_url_over_https(url=env[name])
        uv = self._uv()
        if uv:
            env["ANTON_UV_PATH"] = uv

        # scratchpad_boot no longer auto-installs on ModuleNotFoundError, so
        # this var (and _read_result's install-span handling below) is dead;
        # left wired rather than reworking the kill-window logic in one pass.
        env["ANTON_CELL_INSTALL_TIMEOUT"] = str(CoreSettings().cell_install_timeout)

        # Namespace snapshot path (ENG-1124). The boot script reads
        # ANTON_SCRATCHPAD_SESSION_PATH and nothing ever set it, so it fell back to a
        # hardcoded "/anton_scratchpad_session.pkl" — the filesystem root, which no
        # Cowork process can write to. Every save failed and every failure was
        # discarded, so state never survived a turn. This is the only place that knows
        # the pad name, so it is where the path is composed.
        snapshot = self._session_snapshot_path(create=True)
        if snapshot is not None:
            env["ANTON_SCRATCHPAD_SESSION_PATH"] = str(snapshot)
        else:
            # Leaving it unset makes the boot script *report* that state will not
            # persist, rather than silently pretending it does.
            env.pop("ANTON_SCRATCHPAD_SESSION_PATH", None)

        # The workspace root, for resolving agent-authored modules when the snapshot
        # is loaded (ENG-1366). Python puts the *script's* directory on `sys.path`,
        # never the cwd, so a helper the agent wrote into the workspace and imported
        # on turn 1 (via its own `sys.path.insert`) is unimportable in the fresh
        # process that loads the snapshot — and dill stores those objects by
        # reference to their defining module, so the import failure discarded the
        # whole namespace.
        #
        # Set ONLY from the explicit workspace arg, never from `os.getcwd()`: with no
        # workspace bound the cwd is whatever launched the parent server (cowork's own
        # install directory), which must never go on the scratchpad's `sys.path`.
        # Persistence is process-global (`ANTON_SCRATCHPAD_PERSIST_SESSION`), so the
        # loader is reachable from contexts that never opted in — the credential probe
        # among them — and this keeps it inert for all of them.
        if self._cell_working_directory is not None:
            env["ANTON_SCRATCHPAD_WORKSPACE_PATH"] = str(Path(self._cell_working_directory).resolve())
        else:
            env.pop("ANTON_SCRATCHPAD_WORKSPACE_PATH", None)

        _anton_root = str(Path(__file__).resolve().parent.parent.parent.parent)
        python_path = env.get("PYTHONPATH", "")
        if _anton_root not in python_path:
            env["PYTHONPATH"] = _anton_root + (
                os.pathsep + python_path if python_path else ""
            )

        # An unbound session inherits the parent's cwd. Passing a deleted worktree
        # to the spawn raises instead of running the cell in the project checkout.
        proc_cwd = str(self._cell_working_directory) if self._cell_working_directory is not None else None

        # Only the keys the .env set are judged as .env keys. A held key the
        # filter keeps stays the server's, so naming it in the .env must not
        # carry that value past the allowlist; one the filter drops takes the .env value.
        # One value for both steps: the replacement must judge a name as the filter will.
        host_basics = policy is None
        if filtered:
            overlaid += _overlay_where_the_filter_drops_the_parent(
                env, overlay, overlaid, host_basics=host_basics
            )
        if policy is not None:
            env = policy.child_env(env, overlay_keys=overlaid)
        elif filtered:
            env = agent_env(
                env,
                overlay_keys=overlaid,
                ds_env=self._scratchpad_ds_env or {},
                host_basics=host_basics,
            )

        async def spawn() -> asyncio.subprocess.Process:
            if policy is None:
                cell_argv, cell_env = self._confined(argv, env)
                proc = await asyncio.create_subprocess_exec(
                    *cell_argv,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    limit=_PAD_LINE_MAX,
                    env=cell_env,
                    cwd=proc_cwd,
                    start_new_session=(sys.platform != "win32"),
                )
                self._drain_stderr(proc)
                return proc
            launch: SandboxedSpawn | None = None
            launch_lock = threading.Lock()
            launch_abandoned = False

            def prepare_launch() -> None:
                nonlocal launch
                prepared = policy.launch(argv, env=env)
                # Cancelling the worker task can finish the caller before this
                # thread. Transfer ownership only while the caller still waits.
                with launch_lock:
                    if not launch_abandoned:
                        launch = prepared
                        return
                prepared.close()
                prepared.refusal()

            try:
                await self._run_venv_work(prepare_launch)
                assert launch is not None
                proc = await asyncio.create_subprocess_exec(
                    *launch.argv,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    limit=_PAD_LINE_MAX,
                    env=launch.env,
                    cwd=proc_cwd,
                    start_new_session=(sys.platform != "win32"),
                    pass_fds=launch.pass_fds,
                )
            except BaseException:
                with launch_lock:
                    launch_abandoned = True
                if launch is not None:
                    launch.refusal()
                raise
            finally:
                if launch is not None:
                    launch.close()
            self._release_cell_launch()
            self._cell_launch = launch
            self._drain_stderr(proc)
            return proc

        if policy is not None:
            # A launcher that cannot start says nothing about the venv, so the
            # venv and saved state stay.
            try:
                self._proc = await spawn()
            except SandboxUnavailable:
                raise
            except (OSError, ValueError) as exc:
                raise SandboxUnavailable(f"could not start the sandbox launcher: {exc}") from exc
            return

        def folder_missing() -> bool:
            # A deleted cells' folder, such as a removed worktree, fails the
            # spawn as a missing file too, and says nothing about the venv.
            return proc_cwd is not None and not os.path.isdir(proc_cwd)

        try:
            try:
                self._proc = await spawn()
            except FileNotFoundError:
                if folder_missing():
                    raise
                # Pads with this name in this workspace share the venv, and a
                # healthy check holds no lock. Another pad's cleanup() can
                # delete the venv between that check and this spawn, so check
                # again (rebuilding if it is gone) and spawn once more.
                await self._run_venv_work(self._ensure_venv)
                self._proc = await spawn()
        except (FileNotFoundError, PermissionError, OSError) as exc:
            if folder_missing():
                where = "this chat's checkout" if self._in_worktree else "the project folder"
                raise RuntimeError(
                    f"Failed to start scratchpad: {where} {proc_cwd} no longer exists, so no cell can run there."
                ) from exc
            await self._run_venv_work(self._nuke_venv)
            raise RuntimeError(
                f"Failed to start scratchpad: {exc}. "
                "The Python venv has been deleted and will be recreated on next attempt."
            ) from exc

    @property
    def process_running(self) -> bool:
        """Whether the pad's process is up: `execute_streaming` starts a new
        one first when it isn't (`_auto_resume`)."""
        return self._proc is not None and self._proc.returncode is None

    async def resume(self) -> None:
        """Restart a dead process WITHOUT discarding its namespace snapshot.

        Recovery from something the agent did not ask for — a watchdog kill, a
        crash — so the last COMPLETED cell's state (dumped to disk after every
        cell, ENG-1124) is exactly what should come back. `start()` below
        already reloads the snapshot whenever ANTON_SCRATCHPAD_SESSION_PATH
        points at one, so there is no separate load path to write here — the
        only thing this adds over a bare restart is NOT calling
        `_discard_session_snapshot()` first, which is what `reset()` does.

        Called automatically by `execute_streaming()` when it finds the
        process dead (see `_auto_resume`) — the agent never has to ask for
        this explicitly.
        """
        await self._stop_process()
        await self.start()

    async def reset(self) -> None:
        """Kill the process, clear cells, and restart — discarding all state,
        including the on-disk namespace snapshot.

        Deliberately different from `resume()`: `reset` is the agent's
        explicit "wipe everything" ask (or the auto-resume fallback below
        giving up on resume()), so the snapshot has to go too. Since the
        namespace is now snapshotted to disk (ENG-1124), leaving it in place
        would mean `start()` below reloads it and `reset` silently stops
        resetting anything. Also clears the auto-resume death counter —
        whatever was wrong before, a reset is a clean slate either way.
        """
        await self._stop_process()
        self.cells.clear()
        self.compacted_cells = ()
        # Before the discard: under a sandbox policy a refused health check
        # raises here, and the saved namespace must outlive a refusal.
        await self._run_venv_work(self._remove_broken_venv)
        self._discard_session_snapshot()
        self._consecutive_deaths = 0
        await self.start()

    async def _auto_resume(self) -> bool:
        """Best-effort recovery from a dead scratchpad process (ENG-1273).

        Called from the top of `execute_streaming()` when the process isn't
        running. Tries `resume()` first, so the pad comes back with the
        namespace as of the last completed cell intact. After
        `_MAX_CONSECUTIVE_AUTO_RESUMES` deaths in a row with `resume()`
        itself never once producing a live process in between, `resume()`
        clearly isn't fixing whatever is wrong, so this falls back to a
        full `reset()` instead of retrying `resume()` forever.

        The counter tracks resume() FAILING to come back alive, not cells
        getting killed: a resume that succeeds — proven by the process
        being alive right after — zeroes it immediately, even if the cell
        that runs next gets killed for its own reasons (e.g. running over
        its own time budget). Otherwise a batch of several legitimately
        slow cells in a row would trip the fallback and wipe state for a
        reason that has nothing to do with resume() failing (final-review
        finding, ENG-1273).

        Returns whether the process is running afterward. Never raises — a
        `resume()`/`reset()` failure (e.g. the venv itself won't come up) is
        reported via `_last_resume_error` and a False return, so the caller
        can degrade to an error Cell instead of crashing the turn.
        """
        self._last_resume_refused = False
        if self._consecutive_deaths >= self._MAX_CONSECUTIVE_AUTO_RESUMES:
            try:
                await self.reset()
            except Exception as exc:
                self._last_resume_error = str(exc)
                self._last_resume_refused = isinstance(exc, (SandboxUnavailable, SeatbeltUnavailable))
                return False
            if self._proc is None or self._proc.returncode is not None:
                self._last_resume_error = "process not running after reset"
                return False
            self._consecutive_deaths = 0
            self._pending_recovery_note = (
                f"Scratchpad kept dying after {self._MAX_CONSECUTIVE_AUTO_RESUMES} "
                "resume attempts, so it was fully reset (all state cleared, "
                "including the saved namespace) before running this cell."
            )
            return True

        self._consecutive_deaths += 1
        try:
            await self.resume()
        except (SandboxUnavailable, SeatbeltUnavailable) as exc:
            # The sandbox refused, not the pad: a refusal never counts toward
            # the reset that discards the saved namespace.
            self._consecutive_deaths -= 1
            self._last_resume_error = str(exc)
            self._last_resume_refused = True
            return False
        except Exception as exc:
            self._last_resume_error = str(exc)
            return False
        if self._proc is None or self._proc.returncode is not None:
            self._last_resume_error = "process not running after resume"
            return False
        self._consecutive_deaths = 0
        return True

    async def close(self) -> None:
        """Kill the process and save requirements; preserve the venv."""
        cancelled = await self._drain_runtime_work(*self._venv_workers, *self._pending_starts)
        await self._stop_process()
        if self._venv_dir is not None:
            self._save_requirements()
            self._venv_dir = None
            self._venv_python = None
        if cancelled is not None:
            raise cancelled

    async def cancel(self) -> None:
        """Kill the current cell and restart the runtime."""
        if self._proc is None or self._proc.returncode is not None:
            return
        self._kill_tree()
        try:
            await asyncio.wait_for(self._proc.wait(), timeout=5)
        except asyncio.TimeoutError:
            pass
        running, self._running_code = self._running_code, None
        self._record_cell(
            Cell(
                # The cell the cancel stopped, so the write check reads what
                # it may have written before it stopped.
                code=running if running is not None else "# (cancelled by user)",
                stdout="",
                stderr="",
                error="Cancelled by user.",
                description="Cancelled",
                # Its process is gone, so it kept none of its names, and the
                # start below runs the next cell in a new process.
                stopped_at=NOTHING_KEPT,
                ended_process=True,
            )
        )
        self._proc = None
        await self.start()

    async def cleanup(self) -> None:
        """Kill process and delete the venv entirely."""
        cancelled = await self._drain_runtime_work(*self._venv_workers, *self._pending_starts)
        try:
            await self._stop_process()
            await self._run_venv_work(self._nuke_venv)
        finally:
            # A Stop during the delete still drops the namespace, so a later
            # pad with this name starts empty instead of restoring it.
            self._discard_session_snapshot()
        if cancelled is not None:
            raise cancelled

    async def execute_streaming(
        self,
        code: str,
        *,
        description: str = "",
        estimated_time: str = "",
        estimated_seconds: int = 0,
        user_text: bool = False,
    ):
        """Async generator: yields progress strings then a final Cell.

        `user_text` says the caller shows the user what the cell passes to
        print_to_user(): each call then comes as a `UserText`. Without it the
        helper prints the text to the cell's output.
        """
        recovery_note: str | None = None
        if self._proc is None or self._proc.returncode is not None:
            # ENG-1273: a dead process (watchdog kill, crash, or anything
            # else) recovers automatically here rather than making the agent
            # discover it and call reset — which used to be the only path,
            # and which throws away the very state ENG-1124 started saving.
            if not await self._auto_resume():
                if self._last_resume_refused:
                    # A reset would discard the saved namespace and then be
                    # refused the same way, so the agent is not sent to it.
                    advice = (
                        "The sandbox refused the start, so the venv and the saved "
                        "state are kept, and a reset would be refused too."
                    )
                else:
                    advice = "Use reset to restart with a clean state."
                yield scrub_cell(Cell(
                    code=code,
                    stdout="",
                    stderr="",
                    error=(
                        "Scratchpad process is not running and could not be "
                        "recovered automatically "
                        f"({self._last_resume_error or 'unknown error'}). "
                        f"{advice}"
                    ),
                    description=description,
                    estimated_time=estimated_time,
                    stopped_at=NOTHING_KEPT,
                    ended_process=True,
                ))
                return
            # Grabbed once and cleared immediately: whatever happens to THIS
            # cell (succeeds, errors, or is killed again), the note must
            # reach the agent exactly once, attached to this cell's result —
            # never left dangling on a later, unrelated one.
            recovery_note = self._pending_recovery_note
            self._pending_recovery_note = None

        # Fresh salvage state per cell: _read_result accumulates the worker's
        # stdout chunks here so a kill/crash can still report partial output.
        self._salvage: list[str] = []
        self._salvage_dropped = False

        await self._refresh_credential()
        payload = self.code_to_run(code) + "\n" + CELL_DELIM + "\n"
        guard = self.guard_for(code)
        if guard is not None:
            payload = f"{CELL_GUARD_MARKER} {guard.to_json()}\n" + payload
        trace = get_trace_context()
        if trace is not None:
            payload = f"{CELL_TRACE_MARKER} {trace_context_to_json(trace)}\n" + payload
        observer = current_usage_observer()
        if observer is not None:
            config = {"provider": self.usage_provider, "disable_model_failover": observer.disable_model_failover,
                      "report_gateway_attempts": observer.on_gateway_attempt is not None}
            payload = f"{CELL_ACCOUNTING_MARKER} {json.dumps(config)}\n" + payload
        # The turn's remaining image allowance; without it the pad withholds generate_image().
        images = current_turn_images()
        allowed = images.allowance() if images is not None else None
        if allowed is not None:
            line = {"allowed": allowed}
            if allowed == 0 and images.spend_limited():
                line["spend_limit"] = True
            payload = f"{CELL_IMAGES_MARKER} {json.dumps(line)}\n" + payload
        # The turn's remaining video allowance; without it the pad withholds generate_video().
        videos = current_turn_videos()
        video_left = videos.allowance() if videos is not None else None
        if video_left is not None:
            clips, seconds = video_left
            # With the cell's time limit, so a clip's wait ends before the cell's does.
            vline = {"clips": clips, "seconds": seconds, "cell_seconds": int(compute_timeouts(estimated_seconds)[0])}
            if (clips == 0 or seconds == 0) and videos.spend_limited():
                vline["spend_limit"] = True
            payload = f"{CELL_VIDEOS_MARKER} {json.dumps(vline)}\n" + payload
        # The turn's remaining audio calls; without them the pad withholds its audio helpers.
        audio = current_turn_audio()
        audio_left = audio.allowance() if audio is not None else None
        if audio_left is not None:
            aline = {"calls": audio_left, "cell_seconds": int(compute_timeouts(estimated_seconds)[0])}
            if audio_left == 0 and audio.spend_limited():
                aline["spend_limit"] = True
            payload = f"{CELL_AUDIO_MARKER} {json.dumps(aline)}\n" + payload
        # A child process the cell starts shares the pad's stdout, so only the
        # result block under this cell's own token is its result (`CELL_TOKEN_MARKER`).
        token = secrets.token_hex(16)
        shown = None
        if user_text:
            payload = f'{CELL_USER_TEXT_MARKER} {{"allowed": true}}\n' + payload
            shown = UserTextReader(token)
        payload = f"{CELL_TOKEN_MARKER} {token}\n" + payload
        try:
            self._proc.stdin.write(_encode_cell_payload(payload))  # type: ignore[union-attr]
            self._running_code = code
            await self._proc.stdin.drain()  # type: ignore[union-attr]
        except (BrokenPipeError, ConnectionResetError):
            self._running_code = None
            if self._cell_sandbox is None:
                raise
            # The launcher refused and exited before the cell could run.
            refusal = await self._dead_cell_refusal()
            yield scrub_cell(Cell(
                code=code,
                stdout="",
                stderr="",
                error=str(refusal) if refusal is not None else "Process exited unexpectedly.",
                description=description,
                estimated_time=estimated_time,
                logs=recovery_note or "",
                stopped_at=NOTHING_KEPT,
                ended_process=True,
            ))
            return

        total_timeout, inactivity_timeout = compute_timeouts(estimated_seconds)

        try:
            result_data: dict | None = None
            async for item in self._read_result(
                token=token,
                total_timeout=total_timeout,
                inactivity_timeout=inactivity_timeout,
                user_text=shown,
            ):
                if isinstance(item, (str, UserText, StreamWebSources)):
                    yield item
                else:
                    result_data = item
        except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
            self._kill_tree()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=5)
            except asyncio.TimeoutError:
                pass
            if self._snapshot_configured():
                state_note = (
                    "This cell's own progress is lost, but the scratchpad's "
                    "namespace as of the last completed cell was already "
                    "saved to disk — the next exec call restores it "
                    "automatically, so you do not need to call reset for "
                    "this. Use reset only if you want to deliberately wipe "
                    "all state instead."
                )
            else:
                state_note = (
                    "This cell's state is lost, and this scratchpad has no "
                    "session persistence configured, so nothing survives "
                    "the restart. Use reset if you want a clean slate — "
                    "either way the next exec call starts from an empty "
                    "namespace."
                )
            # A cancellation carries no message; name it so the error still
            # leads with its cause like every other kill.
            error_msg = f"{str(exc) or 'Cancelled'}. {state_note}"
            salvaged = _salvage_tail(self._salvage, self._salvage_dropped)
            if LAST_OUTPUT_NAME in code:
                salvaged = _redact_cut_secrets(salvaged)
            if salvaged:
                error_msg += (
                    "\n\nPartial output from before the kill was recovered "
                    "and is shown in stdout (current to within one heartbeat "
                    "interval) — use it to determine which side effects "
                    "already happened."
                )
            elif self._salvage:
                error_msg += (
                    "\n\nThe cell printed output before the kill, but it was "
                    "withheld: it was cut and could not be scrubbed "
                    "safely. Do not assume no side effects happened."
                )
            cell = Cell(
                code=code,
                stdout=salvaged,
                stderr="",
                error=error_msg,
                description=description,
                estimated_time=estimated_time,
                logs=recovery_note or "",
                stopped_at=NOTHING_KEPT,
                ended_process=True,
            )
            self._running_code = None
            cell = self._record_cell(cell)
            # A Stop or a host's watchdog cancels the task running this cell.
            # With the cell killed and recorded, that cancel goes on up and
            # ends the turn; stopped here, the turn would read the error cell
            # and make its next model call. It is raised before the yield,
            # because a consumer that stops at the first Cell, as execute()
            # does, never resumes this generator to receive it. Only a
            # CancelledError re-raises, so a cell past its own budget
            # (TimeoutError) still yields its error cell. cancelling() is
            # checked too, so a CancelledError that leaks up from something
            # the cell awaited, with no cancel() on this task, yields its
            # cell like any other kill. The CLI opts out of propagation.
            if self._cancel_ends_turn and isinstance(exc, asyncio.CancelledError):
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    raise
            yield cell
            return
        except Exception as exc:
            cell = Cell(
                code=code,
                stdout="",
                stderr="",
                error=(
                    f"Scratchpad result could not be read: {exc}. "
                    "The scratchpad is still running — you can retry."
                ),
                description=description,
                estimated_time=estimated_time,
                logs=recovery_note or "",
            )
            self._running_code = None
            cell = self._record_cell(cell)
            yield cell
            return

        if result_data is None:
            # The process died mid-cell: the next cell gets the namespace as
            # of the last one that completed, from the snapshot
            # `LocalScratchpadRuntime.resume` reloads.
            result_data = {
                "stdout": "",
                "stderr": "",
                "error": "Process exited unexpectedly.",
                "stopped_at": NOTHING_KEPT,
                "ended_process": True,
            }

        for pkg in result_data.get("auto_installed") or []:
            self._installed_packages.add(pkg.lower())

        logs = result_data.get("logs", "")
        if recovery_note:
            logs = f"{recovery_note}\n\n{logs}" if logs else recovery_note
        stdout = result_data.get("stdout", "")
        if "stdout_head" in result_data:
            stdout = _clip_stdout(
                result_data["stdout_head"],
                result_data["stdout_total"],
                result_data.get("cwd_note", ""),
                result_data["stdout_tail"],
                saved=result_data["last_output_saved"],
            )
        error = result_data.get("error")
        stderr = _stderr_end(result_data.get("stderr", ""), result_data.get("stderr_total"))
        if LAST_OUTPUT_NAME in code:
            stdout, stderr, logs = (_redact_cut_secrets(text) for text in (stdout, stderr, logs))
            if error:
                error = _redact_cut_secrets(error)
        cell = Cell(
            code=code,
            stdout=stdout,
            stderr=stderr,
            error=error,
            description=description,
            estimated_time=estimated_time,
            logs=logs,
            stopped_at=stopped_line(result_data.get("stopped_at")),
            ended_process=result_data.get("ended_process") is True,
        )
        self._running_code = None
        cell = self._record_cell(cell)
        if cell.ended_process and self._proc is not None and self._proc.returncode is None:
            # The exit can be reaped after the result arrives; until then the
            # next cell sees a live process and writes to its closed pipe.
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=5)
            except asyncio.TimeoutError:
                logger.debug(
                    "scratchpad %s: cell reported its process ended, but pid %s had not exited after 5s",
                    self.name, self._proc.pid,
                )
                await self._stop_process()
        # The process proved itself alive by completing this round trip —
        # whatever earlier death streak led here (if any) is over. This is
        # in addition to (not instead of) the reset inside _auto_resume()
        # when a resume succeeds — that one covers a cell that gets killed
        # right after a successful resume; this one covers the steady-state
        # case where the pad was never dead to begin with.
        if self._proc is not None and self._proc.returncode is None:
            self._consecutive_deaths = 0
        yield cell

    async def _read_result(
        self,
        *,
        token: str,
        total_timeout: float | None = None,
        inactivity_timeout: float | None = None,
        user_text: UserTextReader | None = None,
    ):
        """Read stdout until the result block under the cell's `token`; yield
        progress strings, and what `user_text` reads, then dict. A result block under another token or
        none, which a child process the cell started printed, or which the
        pad wrote for an earlier cell, is not this cell's result."""
        import time as _time

        result_start, result_end = result_markers(token)
        observer = current_usage_observer()
        trace = get_trace_context()
        conversation = trace.session_id if trace is not None else None
        call_parts: list[str] | None = []

        s = CoreSettings()
        if total_timeout is None:
            total_timeout = float(s.cell_timeout_default)
        if inactivity_timeout is None:
            inactivity_timeout = float(s.cell_inactivity_timeout)

        lines: list[str] = []
        in_result = False
        start = _time.monotonic()
        current_inactivity = inactivity_timeout
        last_notice = 0.0
        last_output = 0.0

        # Dead since scratchpad_boot dropped its in-cell auto-installer: the
        # markers this deferral watches for are never emitted anymore. Left
        # in place rather than unpicking it from the kill-window logic below.
        install_budget = float(s.cell_install_timeout)
        installing: str | None = None
        install_started = 0.0
        pre_install_total = total_timeout
        pre_install_inactivity = current_inactivity

        # A budget kill with zero salvaged output is ambiguous: a stuck call
        # and silent heavy work look identical from outside, so the message
        # says so instead of implying "too heavy" (the confident wrong guess
        # that taught the ENG-578 per-item pattern). The phrase routes to its
        # own nudge — lockstep constraint, see the silence-kill raise below.
        def _total_timeout_message() -> str:
            if installing:
                return (
                    f"Cell killed during auto-install of '{installing}' — the "
                    f"install ran past its {install_budget:.0f}s budget and "
                    "grace window without reporting a result"
                )
            base = f"Cell timed out after {total_timeout:.0f}s total"
            if not self._salvage:
                return base + (
                    " without producing any output — either a call is stuck "
                    "or the work is heavier than estimated"
                )
            return base

        while True:
            elapsed = _time.monotonic() - start
            remaining_total = total_timeout - elapsed
            if remaining_total <= 0:
                raise asyncio.TimeoutError(_total_timeout_message())

            line_timeout = min(current_inactivity, remaining_total)
            try:
                raw = await asyncio.wait_for(
                    self._proc.stdout.readline(),  # type: ignore[union-attr]
                    timeout=line_timeout,
                )
            except asyncio.TimeoutError:
                elapsed_now = _time.monotonic() - start
                if elapsed_now >= total_timeout - 0.5:
                    raise asyncio.TimeoutError(_total_timeout_message()) from None
                # Wording is load-bearing in THREE places (ENG-578 lockstep):
                # _select_resilience_nudge routes on "auto-install"/
                # "liveness"/"timed out"/"without producing any output", the
                # ACC kill-loop detector classifies on the same phrases, and
                # observe_scratchpad_cell records only the FIRST 120 chars as
                # the ACC reason — the routing keywords must stay inside that
                # slice. Change all of them together.
                if installing:
                    raise asyncio.TimeoutError(
                        f"Cell killed during auto-install of '{installing}' — "
                        f"no liveness signal for {current_inactivity:.0f}s: "
                        "the worker process died or the installer is wedged; "
                        "the package is likely not installed"
                    ) from None
                # Only two things actually reach this timer now: a dead worker
                # (EOF follows shortly) or one pinned below Python by a native
                # call holding the GIL — a userland deadlock or spin keeps
                # heartbeating and runs to the total budget instead.
                raise asyncio.TimeoutError(
                    f"Cell killed after {current_inactivity:.0f}s without a "
                    "liveness signal from the scratchpad worker — the worker "
                    "process died, or a native call is stuck holding it below "
                    "Python. Deliberate sleeps and blocking calls are kept "
                    "alive automatically, so this is NOT caused by "
                    "quiet-but-working code"
                ) from None

            if not raw:
                # Crash/EOF: attach whatever stdout chunks were salvaged —
                # the process died with side effects possibly already done.
                error = (
                    f"Process exited unexpectedly while auto-installing "
                    f"'{installing}'."
                    if installing
                    else "Process exited unexpectedly."
                )
                if self._cell_sandbox is not None:
                    refusal = await self._dead_cell_refusal()
                    if refusal is not None:
                        error = str(refusal)
                # The next cell gets the namespace as of the last one that
                # completed, from the snapshot `LocalScratchpadRuntime.resume`
                # reloads.
                yield {
                    "stdout": _salvage_tail(self._salvage, self._salvage_dropped),
                    "stderr": "",
                    "error": error,
                    "stopped_at": NOTHING_KEPT,
                    "ended_process": True,
                }
                return

            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")

            # On every line the pad sends, not only bare heartbeats: a cell
            # that prints each tick sends output chunks instead. The pad's
            # model calls read the credential file, so a key renewed during
            # a long cell reaches its later calls.
            await self._refresh_credential()

            if line.startswith(HEARTBEAT_MARKER):
                # Liveness only: arrival already re-armed the readline timer.
                # Do NOT extend current_inactivity here — a bare heartbeat is
                # a machine signal, not evidence of progress; only an
                # explicit progress() call earns that (ENG-1324). This
                # branch only runs when the cell shipped no new output
                # (otherwise STDOUT_CHUNK_MARKER fires instead), so a chatty
                # cell never reaches it.
                if (
                    elapsed - last_output >= _QUIET_NOTICE_AFTER
                    and elapsed - last_notice >= _QUIET_NOTICE_EVERY
                ):
                    last_notice = elapsed
                    if installing:
                        yield (
                            f"still running — installing '{installing}', "
                            f"{elapsed / 60:.0f}m elapsed of "
                            f"~{total_timeout / 60:.0f}m budget"
                        )
                    else:
                        yield (
                            f"still running — {elapsed / 60:.0f}m elapsed of "
                            f"~{total_timeout / 60:.0f}m budget"
                        )
                continue

            if line.startswith(STDOUT_CHUNK_MARKER):
                # Salvage: accumulate silently (arrival is also liveness).
                # Keep the TAIL when over budget — after a kill the newest
                # output ("sent 47/50") is the valuable part, unlike normal
                # stdout truncation which keeps the head.
                try:
                    chunk = json.loads(line[len(STDOUT_CHUNK_MARKER) :].strip())
                except json.JSONDecodeError:
                    chunk = ""
                if isinstance(chunk, str) and chunk:
                    last_output = elapsed
                    if _add_salvage_chunk(self._salvage, chunk):
                        self._salvage_dropped = True
                continue

            if line.startswith(IMAGE_MARKER):
                _record_pad_image(line[len(IMAGE_MARKER):])
                continue

            if line.startswith(VIDEO_MARKER):
                _record_pad_video(line[len(VIDEO_MARKER):])
                continue

            if line.startswith(AUDIO_MARKER):
                _record_pad_audio(line[len(AUDIO_MARKER):])
                continue

            if observer is not None and line.startswith(f"{CALL_RECORD_PART_MARKER} {token} "):
                piece = line.split(" ", 2)[2]
                if call_parts is not None and len(call_parts) < CALL_RECORD_MAX_PARTS - 1 and len(piece) <= CALL_RECORD_CHUNK_CHARS:
                    call_parts.append(piece)
                else:
                    call_parts = None
                continue
            if observer is not None and line.startswith(f"{CALL_RECORD_MARKER} {token} "):
                from pydantic import ValidationError

                if call_parts is None:
                    logger.warning("oversized scratchpad call record")
                    call_parts = []
                    continue
                call_parts.append(line.split(" ", 2)[2])
                payload = "".join(call_parts)
                call_parts.clear()
                try:
                    call = ProviderUsageRecord.model_validate_json(payload)
                except ValidationError:
                    logger.warning("unreadable scratchpad call record (%d chars)", len(payload))
                else:
                    # Only the active host observer can bind this call to a turn.
                    payer = self.usage_provider or self._coding_provider
                    tagged = payer == "mindshub" and call.gateway_session_id == conversation
                    observer.record(call.model_copy(update={
                        "role": "scratchpad", "provider": payer,
                        "gateway_session_id": conversation if tagged else None,
                    }))
                continue
            if observer is not None and line.startswith(f"{GATEWAY_REQUEST_MARKER} {token} "):
                session_id = line.split(" ", 2)[2].strip()
                if self.usage_provider == "mindshub" and session_id == conversation:
                    observer.gateway_request(session_id)
                continue
            if observer is not None and line.startswith(f"{GATEWAY_ATTEMPT_MARKER} {token} "):
                # Match the host-owned conversation before accepting an attempt from this pad.
                try:
                    attempt = json.loads(line.split(" ", 2)[2])
                except ValueError:
                    continue
                if (self.usage_provider == "mindshub" and conversation and isinstance(attempt, list)
                        and len(attempt) == 2 and attempt[0] == conversation):
                    trace_id = attempt[1]
                    if trace_id is None or isinstance(trace_id, str) and re.fullmatch(r"[0-9a-f]{32}", trace_id):
                        observer.gateway_attempt(conversation, trace_id)
                continue

            if line.startswith(WEB_SOURCES_MARKER):
                try:
                    found = _pad_web_sources(line[len(WEB_SOURCES_MARKER):])
                except Exception:
                    # Display only: never fail the cell over it.
                    logger.warning("unreadable scratchpad web sources line (%d chars)", len(line))
                    found = None
                if found is not None:
                    yield found
                continue

            if line.startswith(USAGE_MARKER) and usage_log_enabled():
                # Logged as it arrives, so a cell killed later keeps the calls it made.
                # Off, the pad was not asked to send usage, so a line like this is cell output.
                try:
                    record = scratchpad_usage_record(json.loads(line[len(USAGE_MARKER) :]))
                except json.JSONDecodeError:
                    record = None
                if record is None:
                    # Length only: the line is raw cell output and may hold a secret.
                    logger.warning("unreadable scratchpad usage line (%d chars)", len(line))
                else:
                    log_usage_record(record)
                continue

            if line.startswith(PROGRESS_MARKER):
                last_output = elapsed
                current_inactivity = max(
                    current_inactivity, float(s.cell_inactivity_after_progress)
                )
                message = line[len(PROGRESS_MARKER) :].strip()
                yield message
                continue

            if line.startswith(USER_TEXT_MARKER):
                last_output = elapsed
                shown = user_text.read(line) if user_text is not None else None
                if shown is not None:
                    yield shown
                continue

            if line.startswith(INSTALL_START_MARKER):
                # `elapsed` is stale by up to the readline wait — recompute,
                # or the install loses that much of its budget.
                now = _time.monotonic() - start
                installing = line[len(INSTALL_START_MARKER) :].strip()
                install_started = now
                pre_install_total = total_timeout
                pre_install_inactivity = current_inactivity
                total_timeout = max(
                    total_timeout, now + install_budget + _INSTALL_GRACE
                )
                current_inactivity = max(
                    current_inactivity, install_budget + _INSTALL_GRACE
                )
                yield f"Installing {installing}..."
                continue

            if line.startswith(INSTALL_END_MARKER):
                if installing is not None:
                    # Install time doesn't count against the cell's budget.
                    now = _time.monotonic() - start
                    total_timeout = pre_install_total + (now - install_started)
                    current_inactivity = pre_install_inactivity
                    installing = None
                continue

            if line == result_start:
                in_result = True
                continue
            if line == result_end:
                break
            if in_result:
                lines.append(line)

        raw_text = "\n".join(lines)
        try:
            yield json.loads(raw_text)
        except json.JSONDecodeError:
            try:
                start_idx = raw_text.index("{")
                end_idx = raw_text.rindex("}") + 1
                yield json.loads(raw_text[start_idx:end_idx])
            except (ValueError, json.JSONDecodeError):
                yield {
                    "stdout": raw_text,
                    "stderr": "",
                    "logs": "",
                    "error": "Scratchpad result was malformed (JSON parse failed). "
                    "Output above may be partial.",
                }

    async def _dead_cell_refusal(self) -> SandboxUnavailable | None:
        """The launcher's refusal behind a cell process that ended, if that is why it ended.

        Read from the launch's refusal pipe, never from the process's exit
        code or stderr, which agent code controls once the target runs.
        """
        proc, launch = self._proc, self._cell_launch
        if proc is None or launch is None:
            return None
        try:
            await asyncio.wait_for(proc.wait(), timeout=5)
        except asyncio.TimeoutError:
            return None
        return launch.refusal()

    def _release_cell_launch(self) -> None:
        """Close the refusal pipe of the cell's last launch, if any."""
        if self._cell_launch is not None:
            self._cell_launch.refusal()
            self._cell_launch = None

    async def install_packages(self, packages: list[str]) -> str:
        if not packages:
            return "No packages specified."
        needed = [p for p in packages if p.lower() not in self._installed_packages]
        if not needed:
            return "All packages already installed."
        # Belt for every caller (the tool paths reject earlier, with a typed
        # reason): nothing flag-, URL- or path-shaped may reach pip's argv
        # (ENG-1635 — a single "--index-url=…" entry redirects resolution for
        # the whole call). Lazy import: this module must stay importable
        # without the tools layer.
        from anton.core.utils.scratchpad import reject_invalid_packages

        refused = reject_invalid_packages(needed)
        if refused:
            return refused
        inherited = _inherited_requirements(needed)
        if inherited:
            # Not added to _installed_packages: that set is saved with the pad
            # and trusted when the pad is reused, possibly under a host that
            # no longer has the package. The check is cheap; it runs each time.
            needed = [p for p in needed if p not in inherited]
            if not needed:
                return "All packages already installed."
        await self._run_venv_work(self._ensure_venv)

        uv = self._uv()
        policy = self._cell_sandbox
        # With no policy, an index that needs credentials is reached through an
        # IndexProxy in this process, which holds them: the installer, and the
        # build code it starts, see only a local URL (routed_index_options).
        # Under a policy the credentials are stripped as before.
        index_options: list[str] = []
        pip_source_env: dict[str, str] = {}
        moved: set[str] = set()
        proxies = contextlib.ExitStack()
        proxy: IndexProxy | None = None
        installer_http_proxy: str | None = None
        config_override: str | None = None
        # The environment as the install will see it before the allowlist: a
        # credentialed index the project .env sets is routed like one the
        # server holds, not left to lose its credentials at the filter.
        routing_env: Mapping[str, str] = os.environ
        host_indexes: set[str] = set()
        # The relay alone presents host certificates, including on indexes
        # that have no password. Local wheel sources stay with the installer.
        cert_indexes: set[str] = set()
        installer = "uv" if uv else "pip"
        if policy is None and not self._inherit_server_env:
            routing_env, _ = self._unsandboxed_parent_env()
            host_indexes = server_index_urls(os.environ, installer)
            if index_transport(os.environ, installer=installer)[1]:
                cert_indexes = {url for url in host_indexes if url.lower().startswith("https://")}

        def route(url: str, *, username: str | None, password: str | None) -> str:
            nonlocal proxy
            if proxy is None:
                # The proxy sends the server's credentials upstream, so it
                # reaches the index as the server would: a proxy or client
                # certificate the project .env names never joins that leg.
                ca, client_cert, http_proxy = index_transport(os.environ, installer=installer)
                transport = Transport(
                    ca=ca,
                    client_cert=client_cert,
                    proxy=http_proxy,
                    insecure_hosts=index_insecure_hosts(os.environ, installer=installer),
                )
                proxy = proxies.enter_context(IndexProxy(transport))
            return proxy.route(url, username=username, password=password, host_index=url in host_indexes)

        def build_routes() -> tuple[list[str], set[str], str | None]:
            nonlocal installer_http_proxy
            pip_settings = {}
            if installer == "pip":
                pip_settings = self._installer_pip_settings()
                installer_http_proxy = self._unsandboxed_check_env().get("PIP_PROXY") or pip_settings.get("PIP_PROXY")
            options, replaced = routed_index_options(
                routing_env, installer="uv" if uv else "pip", route=route, server_env=os.environ,
                always_route=cert_indexes, pip_settings=pip_settings,
            )
            if installer == "pip":
                # pip appends CLI list options to its config-file list. An
                # environment setting replaces that list with the routed URLs.
                list_vars = {"--extra-index-url": "PIP_EXTRA_INDEX_URL", "--find-links": "PIP_FIND_LINKS"}
                scalar_options = []
                sources: dict[str, list[str]] = {}
                for option, value in zip(options[::2], options[1::2]):
                    if option in list_vars:
                        sources.setdefault(list_vars[option], []).append(value)
                    else:
                        scalar_options.extend((option, value))
                pip_source_env.update({name: " ".join(values) for name, values in sources.items()})
                options = scalar_options
            override = (
                proxies.enter_context(routed_uv_config(routing_env, os.environ, route, always_route=cert_indexes))
                if uv else None
            )
            return options, replaced, override

        if policy is None and not self._inherit_server_env:
            try:
                # Looking up a stored password may run the keyring command, so
                # the routing stays off the event loop.
                index_options, moved, config_override = await self._run_venv_work(build_routes)
            except BaseException:
                proxies.close()
                raise
        if uv:
            cmd = [uv, "pip", "install", "--python", self._venv_python, *index_options, *needed]
        else:
            # An empty --proxy also clears the one a pip config file sets: with
            # a proxy of its own pip ignores NO_PROXY and would send the local
            # index URL to it (the index proxy uses that proxy itself).
            cmd = [self._venv_python, "-m", "pip", "install", "--no-input"]
            if not self._inherit_server_env:
                # pip also reads client-cert from its config files.
                cmd.extend(["--client-cert", ""])
            if proxy is not None:
                cmd.extend(["--proxy", ""])
            cmd.extend([*index_options, *needed])

        # The proxy serves until the install has finished.
        with proxies:
            _install_timeout = CoreSettings().cell_install_timeout
            launch: SandboxedSpawn | None = None
            if policy is None:
                # UTF-8 mode, so pip/uv output on a non-UTF-8 host locale doesn't
                # come back as mojibake (ENG-824).
                install_env = {k: v for k, v in self._unsandboxed_check_env().items() if k not in moved}
                install_env.update(pip_source_env)
                if uv and not self._inherit_server_env:
                    # The routing judged the config files these two variables
                    # select, so uv reads the same ones: the server's own.
                    for name in ("UV_CONFIG_FILE", "UV_NO_CONFIG"):
                        install_env.pop(name, None)
                        if name in os.environ:
                            install_env[name] = os.environ[name]
                    if config_override is not None:
                        install_env["UV_CONFIG_FILE"] = config_override
                if proxy is not None:
                    # The installer reaches the index proxy on this computer
                    # directly, never through a corporate HTTP proxy. pip
                    # ignores NO_PROXY for its own PIP_PROXY, so that setting
                    # becomes the plain proxy variables, which honour it; the
                    # index proxy uses it for its own leg (index_transport).
                    if not uv:
                        install_env.pop("PIP_PROXY", None)
                        pip_proxy = installer_http_proxy
                        if pip_proxy:
                            for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                                install_env[name] = pip_proxy if "://" in pip_proxy else "http://" + pip_proxy
                    # uv reads NO_PROXY before no_proxy and pip the other way
                    # round, so both carry every host of either, once.
                    bypass: list[str] = []
                    for name in ("NO_PROXY", "no_proxy"):
                        bypass += [h.strip() for h in install_env.get(name, "").split(",") if h.strip()]
                    bypass.append("127.0.0.1")
                    merged = ",".join(dict.fromkeys(bypass))
                    install_env["NO_PROXY"] = install_env["no_proxy"] = merged
                install_argv, install_env = self._confined(cmd, install_env)
                proc = await asyncio.create_subprocess_exec(
                    *install_argv,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    env=install_env,
                )
            else:
                # pip runs the venv's Python and any build backend it fetches, so
                # it is agent code too.
                launch = policy.launch(cmd, env=policy.child_env(self._sandboxed_check_env()))
                try:
                    proc = await asyncio.create_subprocess_exec(
                        *launch.argv,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.STDOUT,
                        env=launch.env,
                        cwd=str(policy.project_dir),
                        pass_fds=launch.pass_fds,
                    )
                except BaseException:
                    launch.refusal()
                    raise
                finally:
                    launch.close()
            try:
                stdout, _ = await asyncio.wait_for(
                    proc.communicate(), timeout=_install_timeout
                )
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return f"Install timed out after {_install_timeout}s."
            finally:
                if launch is not None:
                    # Closes the refusal pipe; the launcher's stderr line in the
                    # output already names a refusal.
                    launch.refusal()
            output = stdout.decode("utf-8", errors="replace")
            if proc.returncode != 0:
                return f"Install failed (exit {proc.returncode}):\n{output}"
            for p in needed:
                self._installed_packages.add(p.lower())
            return output

    def _drain_stderr(self, proc: asyncio.subprocess.Process) -> None:
        """Read and drop the pad's stderr, so a program a cell starts can't
        fill the pipe and block on its next write."""
        stream = getattr(proc, "stderr", None)
        if stream is None:
            return

        async def drain() -> None:
            try:
                while await stream.read(65536):
                    pass
            except (OSError, ValueError):
                pass

        if self._stderr_drain is not None:
            self._stderr_drain.cancel()
        self._stderr_drain = asyncio.create_task(drain())

    async def _stop_process(self) -> None:
        if self._stderr_drain is not None:
            self._stderr_drain.cancel()
            self._stderr_drain = None
        if self._proc is not None and self._proc.returncode is None:
            try:
                self._kill_tree()
                await asyncio.wait_for(self._proc.wait(), timeout=5)
            except (ProcessLookupError, asyncio.TimeoutError):
                pass
        if self._proc is not None:
            pipe = self._proc.stdin
            if pipe is not None:
                if hasattr(pipe, "is_closing"):
                    if not pipe.is_closing():
                        pipe.close()
                else:
                    pipe.close()
        self._proc = None
        self._release_cell_launch()
        if self._boot_path is not None:
            try:
                os.unlink(self._boot_path)
            except OSError:
                pass
            self._boot_path = None

    def _kill_tree(self) -> None:
        if self._proc is None or self._proc.returncode is not None:
            return
        pid = self._proc.pid
        if sys.platform != "win32":
            import signal

            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                try:
                    self._proc.kill()
                except ProcessLookupError:
                    pass
        else:
            self._proc.kill()


def local_scratchpad_runtime_factory(
    *,
    name: str,
    coding_provider: str,
    coding_model: str,
    coding_api_key: str,
    coding_base_url: str,
    cells: list[Cell] | None,
    workspace_path: Path | None,
    session_id: str | None = None,
    scratchpad_ds_env: dict[str, str] | None = None,
    workspace_env_overlay: dict[str, str] | None = None,
    cancel_ends_turn: bool = True,
    cell_sandbox: CellSandbox | None = None,
    coding_api_key_supplier: ApiKeySupplier | None = None,
    coding_flavor: str | None = None,
    internet_research_enabled: bool = True,
    classify_enabled: bool = True,
    scratchpad_web_search_enabled: bool = True,
    image_model: str | None = None,
    video_model: str | None = None,
    audio_profile: dict | None = None,
    inherit_server_env: bool = False,
    seatbelt_sandbox: SeatbeltSandbox | None = None,
    cell_working_directory: Path | None = None,
    artifacts_dir: Path | None = None,
    output_dir: Path | None = None,
    artifact_staging_root: Path | None = None,
    preview_policy: PreviewPolicy | None = None,
    external_search: ExternalSearch | None = None,
) -> ScratchpadRuntime:
    """Build a local pad; every keyword is ``LocalScratchpadRuntime``'s own."""
    return LocalScratchpadRuntime(
        name=name,
        coding_provider=coding_provider,
        coding_model=coding_model,
        coding_api_key=coding_api_key,
        coding_base_url=coding_base_url,
        cells=cells,
        workspace_path=workspace_path,
        cell_working_directory=cell_working_directory,
        artifacts_dir=artifacts_dir,
        output_dir=output_dir,
        session_id=session_id,
        scratchpad_ds_env=scratchpad_ds_env,
        workspace_env_overlay=workspace_env_overlay,
        cancel_ends_turn=cancel_ends_turn,
        cell_sandbox=cell_sandbox,
        coding_api_key_supplier=coding_api_key_supplier,
        coding_flavor=coding_flavor,
        internet_research_enabled=internet_research_enabled,
        classify_enabled=classify_enabled,
        scratchpad_web_search_enabled=scratchpad_web_search_enabled,
        image_model=image_model,
        video_model=video_model,
        audio_profile=audio_profile,
        inherit_server_env=inherit_server_env,
        seatbelt_sandbox=seatbelt_sandbox,
        artifact_staging_root=artifact_staging_root,
        preview_policy=preview_policy,
        external_search=external_search,
    )
