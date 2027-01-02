import contextlib
import io
import json
import os
import sys
import threading
import traceback

import dill

from anton.core.backends.wire import (
    CELL_DELIM,
    CELL_FILENAME,
    CELL_IMAGES_MARKER,
    CELL_VIDEOS_MARKER,
    CELL_AUDIO_MARKER,
    CELL_TOKEN_MARKER,
    CELL_TOOL_BRIDGE_MARKER,
    CELL_TRACE_MARKER,
    CELL_USER_TEXT_MARKER,
    CLASSIFY_ENV,
    ARTIFACTS_ROOT_ENV,
    ARTIFACTS_STAGING_ENV,
    EXPLAINABILITY_QUERIES_NAME,
    IMAGE_MARKER,
    IMAGE_MODEL_ENV,
    VIDEO_MARKER,
    VIDEO_MODEL_ENV,
    AUDIO_MARKER,
    INTERNET_RESEARCH_ENV,
    MISSING_MODULE_HINT,
    USAGE_MARKER,
    USAGE_MARKER_ENV,
    WEB_SEARCH_ENV,
    WEB_SOURCES_MARKER,
    SEARCH_API_KEY_ENV,
    SEARCH_BASE_URL_ENV,
    SEARCH_PRIVATE_ENV,
    SEARCH_PROVIDER_ENV,
    cell_stopped_at,
    heal_surrogate_source,
    result_markers,
)


# --- Python session persistence and namespace injection ---
PERSIST_SESSION = os.environ.get("ANTON_SCRATCHPAD_PERSIST_SESSION", "false").lower() in {"1", "true", "yes", "on"}

# NO default path (ENG-1124). The historical default was "/anton_scratchpad_session.pkl"
# — the filesystem ROOT, which no Cowork process can write to: macOS desktop gets EROFS
# from the sealed system volume, and the hosted container runs as non-root `anton`
# (uid 1000) so `/` is EACCES. Every dump failed, every failure was discarded, and
# session persistence was silently a no-op for ~2 months while reporting as enabled.
# An unset path now disables persistence *loudly* (see `_load_namespace`) rather than
# aiming writes at somewhere unwritable. The caller owns the path: `local.py` composes
# a per-pad, per-conversation one under the workspace and creates the directory.
SESSION_PATH = os.environ.get("ANTON_SCRATCHPAD_SESSION_PATH", "")

# The agent's workspace root, set by `local.py` ONLY when a real workspace is bound
# (ENG-1366). Used to resolve agent-authored modules while the snapshot is loaded —
# see `_workspace_on_syspath`. Empty means "no workspace", and every use is inert.
WORKSPACE_PATH = os.environ.get("ANTON_SCRATCHPAD_WORKSPACE_PATH", "")

# Snapshot size ceiling. Persisting after every cell costs nothing while it always
# fails; once it works, a namespace holding large frames would be rewritten on each
# cell. Above the cap we skip the write and say so, rather than stalling every cell on
# hundreds of MB of pickling.
_SESSION_MAX_DEFAULT = 100 * 1024 * 1024
try:
    SESSION_MAX_BYTES = int(
        os.environ.get("ANTON_SCRATCHPAD_SESSION_MAX_BYTES", str(_SESSION_MAX_DEFAULT))
    )
except ValueError:
    # A malformed override must never stop the scratchpad from booting.
    SESSION_MAX_BYTES = _SESSION_MAX_DEFAULT

# Never snapshot these: rebuilt on every boot, and per-cell state.
_SESSION_EXCLUDE_ALWAYS = frozenset({"__builtins__", EXPLAINABILITY_QUERIES_NAME})

# Helpers this module injects. They are excluded because they are rebuilt fresh each
# boot and some (`get_llm`, `web_search`, `query_minds_data`, `list_minds_schema`, `call_minds_api`)
# close over live network clients that must not be pickled or carried between processes.
#
# Excluded BY IDENTITY, not by name (`_INJECTED_HELPERS` below). Excluding by name
# silently destroyed agent data: `sample` and `progress` are perfectly ordinary
# variable names (`sample = df.sample(100)`), and a name-based skip meant the agent's
# value was dropped from the snapshot and then re-injected as the helper on the next
# turn — so `print(sample)` returned `<function sample>` with no error. If the agent
# rebinds one of these names, its value is data and gets persisted like any other.

# The helper objects this boot actually created, recorded by `_inject_helper` at the
# point of definition. It must NOT be built from `namespace` after injection: on a
# restore the namespace already holds the agent's own value under that name, and
# `setdefault` leaves it there — so reading it back recorded the agent's DATA as though
# it were our helper, and the next dump then excluded it. Symptom: the value survived
# exactly one restart and became `<function sample>` on the second.
_INJECTED_HELPERS: dict = {}


def _ensure_replayable_calls(response) -> None:
    """Make every call on `response` replayable in history (ENG-2420)."""
    import logging as _logging

    from anton.core.llm.provider import ensure_replayable_tool_call, usable_call_id

    calls = getattr(response, "tool_calls", None) or []
    broken = [tc for tc in calls if not (usable_call_id(tc.id) and usable_call_id(tc.name))]
    if broken:
        _logging.getLogger(__name__).error(
            "ENG-2420: %d unreplayable tool call(s) during scratchpad boot.", len(broken),
        )
        for tc in broken:
            ensure_replayable_tool_call(tc)


def _inject_helper(name: str, fn) -> None:
    """Expose a helper to scratchpad code, and remember the object we injected.

    `setdefault`, not assignment: injections run after `_load_namespace`, so a plain
    assign would clobber an agent value restored under this name. Recording and
    injecting in one place keeps the two from drifting apart — that drift was the bug.
    """
    _INJECTED_HELPERS[name] = fn
    namespace.setdefault(name, fn)

# Names whose value dill could not pickle, mapped to the id() of the value that failed.
# Pickling is all-or-nothing per file, so ONE unpicklable object used to lose the whole
# namespace — and the objects that fail are exactly the ones long stateful tasks hold:
# DB connections (`sqlite3.Connection`, psycopg2, pyodbc), sockets (SMTP for a mail
# campaign), and generators. Verified with dill 0.4.1. Remembering the offenders keeps
# the expensive per-key scan to the first cell that hits one; keying on id() means a
# rebind to something picklable is retried rather than excluded forever.
_UNPICKLABLE: dict = {}

# Byte marker of dill's file-handle reconstructor inside a pickle stream. A pickled
# file object is stored as a CALL to `dill._dill._create_filehandle(name, mode, …)`,
# and that call runs `open(name, mode)` at LOAD time — for a `'w'` handle (even an
# already-closed one, e.g. `f` surviving a `with open(path, 'w') as f:` block) the
# open() itself truncates the file on disk. In cloud mode the snapshot is reloaded on
# every turn, so one leftover handle wiped artifact files turn after turn (ENG-1726).
# Scanning the serialised bytes instead of isinstance-checking the value catches
# handles nested inside containers too, and leaves harmless io.StringIO/io.BytesIO
# (which pickle by contents, not by reconstructor) alone.
_FILEHANDLE_MARKER = b"_create_filehandle"

# Persistence notes for the next cell's `logs`. Deliberately NOT `error` — a snapshot
# problem must not make the cell look failed, or it would feed the consecutive-error
# circuit breaker and the resilience nudge.
_session_notes: list[str] = []


# Snapshot envelope (ENG-1366). The payload is name -> individually-pickled bytes
# rather than one pickle of the whole namespace, so ONE value that cannot be rebuilt no
# longer discards every other variable: a pickle stream is a sequential program, and an
# exception part-way through it kills the remainder. The envelope holds nothing but
# str/int/bytes, so opening it can never fail on something the agent made.
#
# A TUPLE, deliberately not a dict. An anton predating this format loads the file and
# accepts ANY dict as the namespace itself — so a dict envelope would hand it a
# namespace containing `values` and `__anton_snapshot__` and nothing else, with the
# agent's real variables silently gone and NOTHING reported. That is precisely the
# silent no-op ENG-1124 was filed to end, and a rollback or an older desktop build
# resuming the conversation is enough to reach it. A non-dict trips that older loader's
# `isinstance(ns, dict)` guard instead, so it starts fresh AND says so. Verified against
# the real staging loader, both ways.
#
# Version 3 adds a fourth item: the sorted names of the DS_* connection variables this
# process started with (ENG-3305). Names only, never values or hashes, because a cell
# can read this file. A variable can hold a copy of a connection secret, and the next
# turn's output scrubber knows only the connections that turn still has. So a snapshot
# that names a DS_* variable this process lacks is deleted unread, and so is one in an
# older format, which names none.
_SNAPSHOT_MAGIC = "__anton_snapshot__"
_SNAPSHOT_VERSION = 3

# Read once at boot, before any cell runs, so a cell that deletes a DS_* variable from
# os.environ cannot drop its name from the snapshot.
_DS_ENV_NAMES = tuple(sorted(name for name in os.environ if name.startswith("DS_")))

_CONNECTION_GONE_NOTE = (
    "A connection this conversation used is gone, so its saved variables were cleared. "
    "Every variable from earlier turns is now undefined; rebuild what you need."
)
_OLD_FORMAT_NOTE = (
    "This scratchpad's saved variables were in an older format that does not record "
    "which connections they came from, so they were cleared. Every variable from "
    "earlier turns is now undefined; rebuild what you need."
)


def _resolved_workspace() -> str | None:
    """The workspace root to make importable during a load, or None.

    Host-supplied (`conversation.project.path` -> `local.py`), never model-influenced:
    the pad NAME reaches the snapshot filename, but nothing the model chooses reaches
    this path. Re-resolved and required to be a real directory here anyway, so a
    malformed value is inert rather than trusted.
    """
    if not WORKSPACE_PATH:
        return None
    try:
        path = os.path.realpath(WORKSPACE_PATH)
    except OSError:
        return None
    return path if os.path.isdir(path) else None


@contextlib.contextmanager
def _workspace_on_syspath():
    """Make agent-authored modules importable for the duration of a snapshot load.

    Python puts the *script's* directory on `sys.path`, never the cwd — so a helper the
    agent wrote into the workspace and imported on turn 1 (having added the path itself)
    is unimportable in the fresh process that loads the snapshot. dill stores such
    objects by reference to their defining module, so that import failure is what
    discarded the whole namespace.

    APPENDED, never inserted at the front: the workspace is the agent's own directory
    and may contain files named after stdlib modules (`types.py`, `logging.py`). At the
    front those would shadow the real ones for the rest of the process; at the back they
    resolve only when nothing else claims the name. Verified both ways.

    Scoped to the load and removed afterwards, so the agent's own cell imports resolve
    exactly as they did before this change.
    """
    path = _resolved_workspace()
    if path is None or path in sys.path:
        yield
        return
    sys.path.append(path)
    try:
        yield
    finally:
        try:
            sys.path.remove(path)
        except ValueError:  # a cell rearranged sys.path mid-load
            pass


def _decode_values(blobs: dict) -> tuple[dict, dict]:
    """Unpickle each value independently. Returns (namespace, {name: reason})."""
    ns: dict = {}
    dropped: dict = {}
    for name, blob in blobs.items():
        if _FILEHANDLE_MARKER in blob:
            # The dump never writes a pickled file handle (ENG-1726), but a snapshot file
            # can still hold one; materialising it re-opens the file in its original
            # mode, truncating it when that mode is 'w'. Refuse to load rather than
            # damage workspace files.
            dropped[name] = "file handle: restoring would re-open (and truncate) the file"
            continue
        try:
            ns[name] = dill.loads(blob)
        except Exception as exc:
            # Per-value, so an unresolvable reference costs one variable, not all of
            # them. Most common cause: an object whose defining module is a .py file
            # the agent wrote and has since renamed or deleted.
            dropped[name] = f"{type(exc).__name__}: {exc}"
    return ns, dropped


# How many per-name failure reasons to spell out. Every dropped NAME is always listed
# — the agent needs those to know what to rebuild — but the reasons are tracebacks-worth
# of text and this note lands on `logs`, i.e. straight into the model's context on the
# next turn. A namespace that drops fifty names would otherwise spend more context
# explaining the loss than the loss cost.
_MAX_DROP_REASONS = 5


def _dropped_load_note(dropped: dict) -> str:
    names = sorted(dropped)
    shown = names[:_MAX_DROP_REASONS]
    detail = "; ".join(f"{name} ({dropped[name]})" for name in shown)
    if len(names) > len(shown):
        detail += f"; … and {len(names) - len(shown)} more"
    return (
        "Scratchpad session restored, but these variables could not be rebuilt and are "
        "now undefined: " + ", ".join(names) + ". Everything else was restored. This "
        "usually means an object whose class or function lives in a .py file this "
        "scratchpad wrote, which has since been renamed, moved or deleted — recreate "
        "those objects rather than relying on them persisting. Details: " + detail
    )


def _discard_snapshot(note: str) -> tuple[dict, str]:
    """Delete the snapshot file unread and start a fresh namespace, saying why."""
    with contextlib.suppress(OSError):
        os.unlink(SESSION_PATH)
    return {"__builtins__": __builtins__}, note


def _load_namespace() -> tuple[dict, str | None]:
    if not PERSIST_SESSION:
        return {"__builtins__": __builtins__}, None
    if not SESSION_PATH:
        return (
            {"__builtins__": __builtins__},
            "Scratchpad session persistence is enabled but "
            "ANTON_SCRATCHPAD_SESSION_PATH is unset, so nothing will survive this "
            "process. Variables and imports are lost when this scratchpad restarts.",
        )
    try:
        # The workspace covers BOTH reads: the per-value decode below, and a legacy
        # single-stream snapshot, which resolves its module references during
        # `dill.load` itself.
        with _workspace_on_syspath():
            with open(SESSION_PATH, "rb") as f:
                raw = dill.load(f)
            if isinstance(raw, tuple) and raw and raw[0] == _SNAPSHOT_MAGIC:
                version = raw[1] if len(raw) > 1 else None
                if isinstance(version, int) and version < _SNAPSHOT_VERSION:
                    return _discard_snapshot(_OLD_FORMAT_NOTE)
                if len(raw) != 4 or version != _SNAPSHOT_VERSION:
                    # A snapshot from a NEWER anton than this one. Refuse it rather
                    # than guess at its shape; the except below reports and starts
                    # fresh, which is the honest degradation.
                    raise TypeError(
                        f"Unsupported scratchpad snapshot version: {raw[1:2]}"
                    )
                if not set(raw[3]) <= set(_DS_ENV_NAMES):
                    return _discard_snapshot(_CONNECTION_GONE_NOTE)
                ns, dropped = _decode_values(raw[2] or {})
            elif not isinstance(raw, dict):
                raise TypeError("Session file did not contain a namespace dict")
            else:
                # A snapshot written before the envelope existed: one stream holding
                # the real objects, with no record of the connections it saw.
                return _discard_snapshot(_OLD_FORMAT_NOTE)
        ns.setdefault("__builtins__", __builtins__)
        return ns, (_dropped_load_note(dropped) if dropped else None)
    except FileNotFoundError:
        # First cell of a brand-new pad — expected, not a problem.
        return {"__builtins__": __builtins__}, None
    except Exception:
        # Now reachable only for a torn/unreadable file or a legacy snapshot that still
        # will not load. Degrading to a fresh namespace is the old behaviour; the
        # difference is that now it is reported.
        return (
            {"__builtins__": __builtins__},
            "Failed to load scratchpad session; starting fresh.\n" + traceback.format_exc(),
        )


class _TooBig(Exception):
    """Raised mid-write once the snapshot passes SESSION_MAX_BYTES."""


class _CappedWriter:
    """File wrapper that aborts the write once it exceeds `limit` bytes.

    Checking the size *after* serialising bounded what we keep but not what it cost:
    a multi-GB namespace still paid a full serialise + write on every cell before being
    deleted, which is the exact cost the cap exists to avoid. Failing fast mid-write
    bounds both.
    """

    def __init__(self, fh, limit: int) -> None:
        self._fh = fh
        self._limit = limit
        self.written = 0

    def write(self, chunk) -> int:
        self.written += len(chunk)
        if self.written > self._limit:
            raise _TooBig()
        return self._fh.write(chunk)

    def flush(self) -> None:
        self._fh.flush()


def _snapshot_payload(ns: dict) -> dict:
    """The subset of `ns` worth persisting."""
    return {
        k: v
        for k, v in ns.items()
        if k not in _SESSION_EXCLUDE_ALWAYS
        # Injected helpers are skipped by IDENTITY, not by name: if the agent rebinds
        # `sample` or `progress` to its own data, that value is data and gets saved.
        and not (k in _INJECTED_HELPERS and v is _INJECTED_HELPERS[k])
        # Known-unpicklable, and still the same object that failed before.
        and _UNPICKLABLE.get(k) != id(v)
    }


def _encode_values(payload: dict) -> tuple[dict, list]:
    """Pickle each value on its own. Returns (blobs, dropped names).

    Isolating values at WRITE time is what lets the load be partial, and it also makes
    an unpicklable value ordinary rather than exceptional: the old code discovered the
    offender by re-walking the whole namespace after a failed bulk dump. Raises
    `_TooBig` as soon as the accumulated size passes the cap, so an oversized namespace
    stops costing a full serialise before being thrown away.
    """
    blobs: dict = {}
    dropped: list = []
    total = 0
    for key, value in payload.items():
        try:
            blob = dill.dumps(value)
        except Exception:
            # Live resources — DB connections, sockets, generators. Remembered by id()
            # so the retry is skipped next cell but a rebind to something picklable is
            # not excluded forever.
            _UNPICKLABLE[key] = id(value)
            dropped.append(key)
            continue
        if _FILEHANDLE_MARKER in blob:
            # File handles pickle without error but must never be persisted: loading
            # them re-runs open() and truncates 'w'-mode files (ENG-1726). Registered
            # in _UNPICKLABLE like any live resource, so the warning fires once and a
            # rebind to real data is retried.
            _UNPICKLABLE[key] = id(value)
            dropped.append(key)
            continue
        total += len(blob)
        if total > SESSION_MAX_BYTES:
            raise _TooBig()
        blobs[key] = blob
    return blobs, dropped


def _write_snapshot(blobs: dict, fd: int) -> None:
    """Serialise the snapshot envelope to the temp file open at `fd`, aborting past the size cap."""
    envelope = (_SNAPSHOT_MAGIC, _SNAPSHOT_VERSION, blobs, _DS_ENV_NAMES)
    with os.fdopen(fd, "wb") as f:
        # _CappedWriter still guards the envelope overhead on top of the value bytes
        # already counted in `_encode_values`.
        dill.dump(envelope, _CappedWriter(f, SESSION_MAX_BYTES))


def _dump_namespace(ns: dict) -> str | None:
    if not PERSIST_SESSION or not SESSION_PATH:
        return None
    payload = _snapshot_payload(ns)
    # The temp's name is new for each write (`<snapshot>.<random>.tmp`, made
    # 0600 with O_EXCL and O_NOFOLLOW): a pad can briefly overlap with its own
    # replacement, and two writers sharing one temp would corrupt each other's
    # snapshot. Nothing at a fixed name, such as a link, is written through or
    # moved over the snapshot, which the next pad loads as code.
    tmp_path: str | None = None

    def _discard_tmp() -> None:
        if tmp_path is None:
            return
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    try:
        blobs, dropped = _encode_values(payload)
        # Write-then-replace. This process is killed abruptly at the end of a turn (and
        # by the inactivity watchdog mid-cell), so writing straight to SESSION_PATH
        # would eventually leave a torn pickle that the next process fails to load.
        # os.replace is atomic within a filesystem.
        candidate = f"{SESSION_PATH}.{os.urandom(8).hex()}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        fd = os.open(candidate, flags, 0o600)
        tmp_path = candidate
        _write_snapshot(blobs, fd)
        os.replace(tmp_path, SESSION_PATH)
    except _TooBig:
        _discard_tmp()
        return (
            f"Scratchpad session NOT saved: the namespace exceeds the "
            f"{SESSION_MAX_BYTES:,}-byte snapshot cap. Variables will not survive a "
            "restart of this scratchpad — write large results to disk (or an artifact) "
            "instead of holding them in memory."
        )
    except Exception:
        _discard_tmp()
        return "Failed to dump scratchpad session.\n" + traceback.format_exc()
    if dropped:
        return (
            "Scratchpad session saved, but these variables could not be preserved and "
            "will be undefined if this scratchpad restarts: "
            + ", ".join(sorted(dropped))
            + ". Objects holding live resources (database connections, sockets, "
            "generators, open or closed file handles) cannot be saved — recreate "
            "them rather than relying on them persisting."
        )
    return None


# Persistent namespace across cells. Keep the load note — discarding it is how the
# broken path went unnoticed; it is surfaced on the first cell's `logs`.
namespace, _session_load_note = _load_namespace()
if _session_load_note:
    _session_notes.append(_session_load_note)
namespace[EXPLAINABILITY_QUERIES_NAME] = []

# The running cell's trace context, read by every helper model call. The main
# loop sets it from the cell's CELL_TRACE_MARKER line.
_cell_trace = None

# The turn's image allowance for the running cell (CELL_IMAGES_MARKER), and the
# images generate_image() took from it. "allowed" None: not offered this cell.
# Taken under the lock: a cell can call the helper from several threads at once.
_cell_images = {"made": 0, "allowed": None, "spend_limit": False}
_cell_images_lock = threading.Lock()
# The turn's video allowance for the running cell (CELL_VIDEOS_MARKER): clips
# and seconds generate_video() may still use. "clips" None: not offered this cell.
_cell_videos = {"clips": None, "seconds": 0, "spend_limit": False, "cell_seconds": None}
_cell_videos_lock = threading.Lock()
# The turn's audio allowance for the running cell (CELL_AUDIO_MARKER): calls
# generate_music(), generate_sfx() and speak() may still make. None: not offered.
_cell_audio = {"calls": None, "spend_limit": False, "cell_seconds": None}
_cell_audio_lock = threading.Lock()

# The host's search key (ENG-6076) leaves the environment at boot, so cell code
# and the processes it starts never see it; web_search() keeps it below.
_search_key = os.environ.pop(SEARCH_API_KEY_ENV, "")

# --- Inject get_llm() for LLM access from scratchpad code ---
_scratchpad_model = os.environ.get("ANTON_SCRATCHPAD_MODEL", "")
if _scratchpad_model:
    try:
        import asyncio as _llm_asyncio

        _scratchpad_provider_name = os.environ.get(
            "ANTON_SCRATCHPAD_PROVIDER", "anthropic"
        )
        if _scratchpad_provider_name in ("openai", "openai-compatible"):
            from anton.core.llm.openai import OpenAIProvider as _ProviderClass
        else:
            from anton.core.llm.anthropic import AnthropicProvider as _ProviderClass

        _llm_ssl_verify = (
            os.environ.get("ANTON_MINDS_SSL_VERIFY", "true").lower() != "false"
        )
        if _scratchpad_provider_name in ("openai", "openai-compatible"):
            # Explicitly pass base_url so Minds/openai-compatible endpoints work.
            # The OpenAI SDK may or may not pick up OPENAI_BASE_URL from env,
            # so we pass it directly to be safe.
            _llm_base_url = os.environ.get("OPENAI_BASE_URL") or os.environ.get(
                "ANTON_OPENAI_BASE_URL"
            )
            _llm_api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get(
                "ANTON_OPENAI_API_KEY"
            )
            _llm_api_version = os.environ.get("ANTON_OPENAI_API_VERSION") or None
            _llm_provider_kwargs: dict = {
                "api_key": _llm_api_key or None,
                "base_url": _llm_base_url or None,
                "ssl_verify": _llm_ssl_verify,
                "api_version": _llm_api_version,
            }
            # OpenAIProvider already defaults to supports_vision=True /
            # vision_format="openai" — every gateway we route openai-compatible
            # requests through (MindsHub/mdb.ai included) normalizes a standard
            # OpenAI image_url block into whatever the resolved backend natively
            # needs, so no per-host override is needed here. Forcing
            # vision_format="anthropic" for every mdb.ai/mindshub.ai host used
            # to assume every model behind it was Claude, which broke non-Claude
            # models sharing the same gateway (ENG-1992).
            # The OpenAI "flavor" sets the API the pad's model calls use and
            # the native web tooling web_search() routes through. The host
            # passes the agent's own in ANTON_SCRATCHPAD_FLAVOR, so a provider
            # on chat completions never sends the pad to the Responses API.
            # Without it, infer one: detect Minds/mdb.ai by HOST, not provider
            # name (always "openai" for an OpenAIProvider even on the minds
            # gateway) — see resolve_web_flavor.
            _llm_flavor = os.environ.get("ANTON_SCRATCHPAD_FLAVOR", "")
            if _llm_flavor not in (
                _ProviderClass.FLAVOR_OPENAI,
                _ProviderClass.FLAVOR_MINDS_PASSTHROUGH,
                _ProviderClass.FLAVOR_OPENAI_COMPATIBLE_GENERIC,
            ):
                _llm_flavor = _ProviderClass.resolve_web_flavor(
                    _scratchpad_provider_name, _llm_base_url
                )
            _llm_provider_kwargs["flavor"] = _llm_flavor
        else:
            _llm_provider_kwargs = {}  # Anthropic doesn't need ssl_verify

        from anton.core.llm.tracing import (
            call_role,
            reset_trace_context,
            set_trace_context,
        )

        _send_usage = os.environ.get(USAGE_MARKER_ENV) == "1"

        def _send_usage_to_host(record):
            # One locked line, like every other _real_stdout writer (see _wire_lock).
            with _wire_lock:
                _real_stdout.write(USAGE_MARKER + " " + json.dumps(record, default=str) + "\n")
                _real_stdout.flush()

        # The host rewrites this file whenever its credential is renewed (a
        # desktop token refresh). Read on every call, not at boot, so a long
        # batch keeps working past the boot-time token's expiry.
        _llm_credential_file = os.environ.get("ANTON_SCRATCHPAD_CREDENTIAL_FILE", "")

        def _current_llm_api_key():
            """The host's current key, or None to keep the boot-time one."""
            if not _llm_credential_file:
                return None
            try:
                with open(_llm_credential_file, encoding="utf-8") as handle:
                    return handle.read().strip() or None
            except OSError:
                return None

        def _new_llm_provider():
            """Build a provider from the pad's model settings. The only place one is built."""
            kwargs = _llm_provider_kwargs
            if "api_key" in kwargs:
                key = _current_llm_api_key()
                if key:
                    kwargs = {**kwargs, "api_key": key}
            provider = _ProviderClass(**kwargs)
            if _send_usage:
                provider.usage_sink = _send_usage_to_host
            return provider

        # Built at boot so a bad setting fails here, leaving the helpers
        # undefined, and so web_search() can ask native_web_tools() without a
        # loop. It never sends a request: every model call gets its own
        # provider from _with_fresh_provider.
        _llm_provider = _new_llm_provider()
        _llm_model = _scratchpad_model

        _LLM_HEARTBEAT_INTERVAL = 10  # seconds between heartbeats during LLM calls

        # The host's search provider for web_search() on a model without native
        # search (ENG-6076).
        _external_search = None
        if _search_key:
            from anton.core.tools.web_tools import SEARCH_PROVIDERS as _SEARCH_PROVIDERS
            from anton.core.tools.web_tools import ExternalSearch as _ExternalSearch

            if os.environ.get(SEARCH_PROVIDER_ENV) in _SEARCH_PROVIDERS:
                _external_search = _ExternalSearch(
                    os.environ[SEARCH_PROVIDER_ENV], _search_key, os.environ.get(SEARCH_BASE_URL_ENV) or None,
                    allow_private=os.environ.get(SEARCH_PRIVATE_ENV) == "allowed",
                )

        async def _run_with_heartbeat(coro):
            """Run an async coroutine while emitting progress heartbeats.

            Survival is covered by the cell-level liveness heartbeat thread;
            these progress lines exist for the user — "Waiting for LLM… (Ns)"
            is visible status during an in-cell LLM call that can block 30s+.
            """

            async def _heartbeat():
                elapsed = 0
                while True:
                    await _llm_asyncio.sleep(_LLM_HEARTBEAT_INTERVAL)
                    elapsed += _LLM_HEARTBEAT_INTERVAL
                    # Same lock as every other _real_stdout writer (see _wire_lock
                    # below): the liveness heartbeat thread is a genuine OS thread
                    # that writes for the whole cell span, including in-cell LLM
                    # calls, so an unlocked write here could land inside another
                    # writer's multi-line block and tear the parent's protocol.
                    with _wire_lock:
                        _real_stdout.write(
                            PROGRESS_MARKER + f" Waiting for LLM… ({elapsed}s)\n"
                        )
                        _real_stdout.flush()

            beat = _llm_asyncio.create_task(_heartbeat())
            try:
                return await coro
            finally:
                beat.cancel()
                try:
                    await beat
                except _llm_asyncio.CancelledError:
                    pass

        async def _with_fresh_provider(call, role="coding"):
            """Await ``call(provider)`` on a provider built for this call, then close it.

            A provider's HTTP pool keeps each connection bound to the event
            loop that opened it, and every sync helper runs on its own
            ``asyncio.run`` loop, closed on return. A provider kept across
            calls hands the next call a connection on a closed loop: "Event
            loop is closed", or a silent resend on SDKs that retry any error.
            Closing in ``finally``, on the loop that used the client, also
            keeps the SDK's finalizer from closing it later on another loop.
            ``aclose()`` closes this provider only; ``close_live_providers()``
            would also close the providers of calls still running beside this
            one, under ``asyncio.gather`` or on other threads.
            """
            provider = _new_llm_provider()
            # Set here, inside the call's own task, because the cell's context
            # does not reach an asyncio.run loop on a worker thread.
            trace_token = set_trace_context(_cell_trace)
            try:
                with call_role(role):
                    return await _run_with_heartbeat(call(provider))
            finally:
                reset_trace_context(trace_token)
                try:
                    await provider.aclose()
                except Exception:
                    pass  # a cleanup-only failure must not replace the call's answer or error

        class _ScratchpadLLM:
            """Sync LLM wrapper for scratchpad use. Mirrors SkillLLM interface."""

            @property
            def model(self):
                return _llm_model

            def complete(
                self, *, system, messages, tools=None, tool_choice=None, max_tokens=4096
            ):
                """Call the LLM synchronously. Returns an LLMResponse.

                Emits "Waiting for LLM…" progress every 10s so the user sees
                status during long API calls (liveness is handled by the
                cell-level heartbeat thread).
                """
                return _llm_asyncio.run(
                    _with_fresh_provider(
                        lambda provider: provider.complete(
                            model=_llm_model,
                            system=system,
                            messages=messages,
                            tools=tools,
                            tool_choice=tool_choice,
                            max_tokens=max_tokens,
                        )
                    )
                )

            async def complete_async(
                self, *, system, messages, tools=None, tool_choice=None, max_tokens=4096
            ):
                """Call the LLM asynchronously. Returns an LLMResponse.

                Use this inside async code (e.g. asyncio.gather) for concurrent
                LLM calls.  Emits heartbeats automatically like complete().
                """
                return await _with_fresh_provider(
                    lambda provider: provider.complete(
                        model=_llm_model,
                        system=system,
                        messages=messages,
                        tools=tools,
                        tool_choice=tool_choice,
                        max_tokens=max_tokens,
                    )
                )

            def generate_object(
                self, schema_class, *, system, messages, max_tokens=4096
            ):
                """Generate a structured object matching a Pydantic model.

                Uses tool_choice to force the LLM to return structured data.
                Supports single models and list[Model].

                The schema-building and unwrapping logic is shared with
                `LLMClient.generate_object` (in the main process) via
                `anton.core.llm.structured` — only the actual provider
                call differs between the two runtime contexts (sync
                subprocess here, async planning there).

                Args:
                    schema_class: A Pydantic BaseModel subclass, or list[Model].
                    system: System prompt.
                    messages: Conversation messages.
                    max_tokens: Max tokens for the LLM call.

                Returns:
                    An instance of schema_class (or a list of instances).
                """
                from anton.core.llm.structured import (
                    build_structured_tool,
                    forced_choice_key,
                    looks_truncated,
                    raise_unusable_tool_call,
                    send_structured,
                    unwrap_structured_response,
                )

                tool, validator_class, is_list = build_structured_tool(
                    schema_class
                )

                async def structured(provider):
                    # Every attempt on this call's provider. The refusal memory
                    # lives in the structured module, so it outlasts the
                    # provider each call builds.
                    async def send(tool_choice, prompt):
                        return await provider.complete(
                            model=_llm_model,
                            system=prompt,
                            messages=messages,
                            tools=[tool],
                            tool_choice=tool_choice,
                            max_tokens=max_tokens,
                        )

                    return await send_structured(
                        send,
                        key=forced_choice_key(provider, _llm_model),
                        tool=tool,
                        system=system,
                        budget=max_tokens,
                    )

                response = _llm_asyncio.run(_with_fresh_provider(structured))

                if not response.tool_calls or any(
                    tc.repaired for tc in response.tool_calls
                ):
                    # Same classification as the async path (ENG-1081), and the
                    # same reason `parse_error` is left to the validation branch.
                    # Nothing retries here, but the message reaches the model as
                    # a traceback, so "you ran out of budget" is actionable
                    # where "did not return structured output" was not.
                    raise_unusable_tool_call(
                        response, tool_name=tool["name"], budget=max_tokens
                    )

                try:
                    return unwrap_structured_response(
                        response.tool_calls[0].input, validator_class, is_list
                    )
                except Exception:
                    if looks_truncated(response, max_tokens):
                        raise_unusable_tool_call(
                            response, tool_name=tool["name"], budget=max_tokens
                        )
                    raise

        _scratchpad_llm_instance = _ScratchpadLLM()

        def get_llm():
            """Get a pre-configured LLM client. No API keys needed."""
            return _scratchpad_llm_instance

        def agentic_loop(
            *, system, user_message, tools, handle_tool, max_turns=10, max_tokens=4096
        ):
            """Run a synchronous LLM tool-call loop.

            The LLM reasons, calls tools via handle_tool(name, inputs) -> str,
            and iterates until it produces a final text response.

            Args:
                system: System prompt for the LLM.
                user_message: Initial user message.
                tools: Tool definitions (Anthropic tool schema format).
                handle_tool: Callback (tool_name, tool_input) -> result_string.
                max_turns: Safety limit on LLM round-trips (default 10).
                max_tokens: Max tokens per LLM call.

            Returns:
                The final text response from the LLM.
            """
            from anton.core.llm.provider import damaged_tool_call_result

            llm = get_llm()
            messages = [{"role": "user", "content": user_message}]

            response = None
            for _ in range(max_turns):
                response = llm.complete(
                    system=system,
                    messages=messages,
                    tools=tools,
                    max_tokens=max_tokens,
                )

                if not response.tool_calls:
                    return response.content

                # Same ENG-2420 belt as the session's tool loop. Blast radius
                # here is only this boot loop's own `messages` list — nothing
                # is persisted to a user conversation — but an unreplayable id
                # still 400s every remaining round of the boot.
                _ensure_replayable_calls(response)

                # Build assistant message with text + tool_use blocks
                assistant_content = []
                if response.content:
                    assistant_content.append({"type": "text", "text": response.content})
                for tc in response.tool_calls:
                    assistant_content.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.input,
                        }
                    )
                messages.append({"role": "assistant", "content": assistant_content})

                # Execute each tool and collect results
                tool_results = []
                for tc in response.tool_calls:
                    # Arguments the model never finished are answered, not
                    # executed — same refusal as the session's tool loops, via
                    # the same shared builder.
                    damaged = damaged_tool_call_result(tc)
                    if damaged is not None:
                        tool_results.append(damaged)
                        continue

                    try:
                        result = handle_tool(tc.name, tc.input)
                    except Exception as exc:
                        result = f"Error: {exc}"
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tc.id,
                            "content": result,
                        }
                    )
                messages.append({"role": "user", "content": tool_results})

            # Hit max_turns
            return response.content if response else ""

        _WEB_SEARCH_SYSTEM = (
            "You are a web research assistant. Use your web search tool to find "
            "current, accurate information and answer the user's query directly "
            "and thoroughly. Prefer recent, reputable sources, and cite the source "
            "URLs you relied on inline or in a short list at the end."
        )

        def web_search(query, *, max_tokens=4096):
            """Answer a query using the configured LLM's native web search.

            Routes ``query`` to a single LLM completion with the provider's
            server-side web search tool enabled — Anthropic ``web_search``,
            OpenAI (BYOK) Responses-API ``web_search``, or the Minds Cloud /
            mdb.ai passthrough, depending on the configured provider. The model
            performs the search server-side and writes the answer in one round
            trip; this returns that narrative answer (a string), which usually
            includes the source links the model cited.

            If the configured provider/endpoint exposes no native web search
            (e.g. a generic OpenAI-compatible endpoint), a short explanatory
            message is returned instead of raising.
            """
            available = _llm_provider.native_web_tools()
            if "web_search" not in available:
                found = _external_web_search(query)
                if found is not None:
                    return found
                return (
                    "web_search is unavailable: the configured LLM "
                    "provider/endpoint does not expose a native web search tool. "
                    "Native web search is available on Anthropic, OpenAI (BYOK), "
                    "and Minds Cloud (mdb.ai)."
                )
            response = _llm_asyncio.run(
                _with_fresh_provider(
                    lambda provider: provider.complete(
                        model=_llm_model,
                        system=_WEB_SEARCH_SYSTEM,
                        messages=[{"role": "user", "content": query}],
                        native_web_tools=available & {"web_search", "web_fetch"},
                        max_tokens=max_tokens,
                    )
                )
            )
            if "web_search" in response.dropped_web_tools:
                # The model never searched: its text is memory, not a result.
                raise RuntimeError(
                    "web_search() is unavailable: no search ran for the current model. If the "
                    "answer needs current web information, tell the user web search is "
                    "unavailable; never present remembered facts as search results."
                )
            _send_web_sources(query, getattr(response, "web_sources", ()))
            return response.content

        def _external_web_search(query):
            """The host's own search provider's results for ``query`` as text, or
            None when the host configured none (ENG-6076). Never raises, as
            web_search() never does: a failure comes back as text starting
            "Web search failed", which no results block starts with."""
            if _external_search is None:
                return None
            try:
                from anton.core.llm.web_sources import web_sources_event
                from anton.core.tools.web_tools import external_search

                found = _llm_asyncio.run(_run_with_heartbeat(external_search(_external_search, str(query), 5)))
            except Exception as exc:
                # The type only: a message could carry the provider's URL.
                return f"Web search failed: {type(exc).__name__}. The search provider could not be reached."
            if found is None:
                return None
            if not found.served:
                # "No results for query: ..." as is; anything else is the provider's error.
                return found.text if found.text.startswith("No results") else f"Web search failed: {found.text}"
            _send_web_sources(query, [
                event for event in [web_sources_event(tool_use_id=None, query=query, sources=found.hits)] if event
            ])
            return found.text

        def _send_web_sources(query, events):
            """Tell the host which pages the search found, so it shows them under
            this cell (ENG-6076). Display only, and it never fails the call."""
            try:
                from anton.core.llm.web_sources import merge_web_sources, web_sources_wire

                found = merge_web_sources(events or (), tool_use_id=None, query=query)
                if found is None:
                    return
                with _wire_lock:
                    _real_stdout.write(WEB_SOURCES_MARKER + " " + json.dumps(web_sources_wire(found)) + "\n")
                    _real_stdout.flush()
            except Exception:
                pass

        def _web_search_off(query, *, max_tokens=4096):
            """Raise: this session answers from the connected data only."""
            raise RuntimeError(
                "Internet research is turned off for this session, so web_search() is "
                "unavailable. Answer from the connected data sources and the user's files."
            )

        def _web_search_zdr_off(query, *, max_tokens=4096):
            """Raise: zero data retention drops the model's native web search."""
            raise RuntimeError(
                "Web search is off because your organization has zero data retention, "
                "so web_search() is unavailable."
            )

        def _send_image_event(record):
            with _wire_lock:
                _real_stdout.write(IMAGE_MARKER + " " + json.dumps(record) + "\n")
                _real_stdout.flush()

        def _pad_path(value):
            """A path argument as an absolute path, mapped like the host tool's `_image_path`:
            `.anton/artifacts/...` under the artifacts root (a cloud pod's mount), or in the
            staging folder for a new artifact staged there, else the workspace."""
            from anton.core.artifacts.staging import map_pad_path

            return map_pad_path(
                os.fspath(value),
                artifacts_root=os.environ.get(ARTIFACTS_ROOT_ENV),
                staging_root=os.environ.get(ARTIFACTS_STAGING_ENV),
                workspace=_resolved_workspace() or os.getcwd(),
            )

        def generate_image(prompt, *, size=None, quality=None, reference_images=None, path=None):
            """Generate one image with the configured image model, save it, return its path.

            ``reference_images`` (paths of PNG, JPEG or WebP files) makes it an
            edit. ``size`` is WIDTHxHEIGHT (1024x1024, 1536x1024, 1024x1536) or
            "auto"; ``quality`` is "auto", "low", "medium" or "high". The image
            is written to ``path`` (relative to the project, or absolute, such
            as a file in an artifact's folder; a taken name gets "-2", "-3",
            ...; the extension .png, .jpg or .webp picks the format), else as
            an image artifact of its own in the project's artifacts folder.
            Returns the absolute path of the file written. Raises with a message to relay
            when the provider refuses, and before any request once the turn's
            image allowance is used up.
            """
            from anton.core.llm import images as _images

            if _scratchpad_provider_name not in ("openai", "openai-compatible"):
                raise RuntimeError(
                    "generate_image() needs a MindsHub or OpenAI connection, and this "
                    "scratchpad's model provider has no images API."
                )
            if _cell_images["allowed"] is None:
                raise RuntimeError("generate_image() is not available in this conversation.")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("generate_image() needs a non-empty prompt")
            size = _images.normalize_size(size)
            quality = _images.normalize_quality(quality)
            output_format = _images.output_format_for(str(path) if path else None)
            if isinstance(reference_images, (str, os.PathLike)):
                reference_images = [reference_images]
            reference_images = list(reference_images or [])
            if len(reference_images) > _images.MAX_REFERENCE_IMAGES:
                raise ValueError(
                    f"at most {_images.MAX_REFERENCE_IMAGES} reference images can be passed, "
                    f"not {len(reference_images)}"
                )
            refs = [_images.load_reference_image(_pad_path(ref)) for ref in reference_images]
            if path:
                # Like the tool, refuse a read-only artifact folder before any request is sent.
                from anton.core.artifacts.staging import folder_is_read_only

                parent = _pad_path(path).parent
                while not parent.exists() and parent != parent.parent:
                    parent = parent.parent
                if folder_is_read_only(parent):
                    raise RuntimeError(
                        f"generate_image() refused: {parent} is read-only for you in this turn, so no request "
                        "was sent. Nothing was written."
                    )
            api_key = _current_llm_api_key() or _llm_provider_kwargs.get("api_key")
            model = _images.resolve_image_model(
                os.environ.get(IMAGE_MODEL_ENV) or os.environ.get("ANTON_IMAGE_MODEL"),
                base_url=_llm_base_url,
                api_key=api_key,
                verify=_llm_ssl_verify,
                mindshub=_images.is_mindshub_endpoint(_llm_flavor, _llm_base_url),
            )
            # Checked and taken just before the request, so a bad argument never
            # uses a slot. A sent request keeps it: a refusal may still be billed.
            with _cell_images_lock:
                allowed = _cell_images["allowed"] or 0
                if _cell_images["made"] >= allowed:
                    why = (
                        "this turn reached its spend limit" if _cell_images["spend_limit"]
                        else "this turn has used up its images (ANTON_MAX_IMAGES_PER_TURN)"
                    )
                    raise RuntimeError(
                        f"generate_image() refused: {why}, so no request was sent. Use the "
                        "images made so far and ask the user before making more."
                    )
                _cell_images["made"] += 1
            _send_image_event({"event": "sent"})
            usage = None
            try:
                result = _llm_asyncio.run(
                    _with_fresh_provider(
                        lambda provider: provider.generate_image(
                            model=model,
                            prompt=prompt,
                            size=size,
                            quality=quality,
                            output_format=output_format,
                            reference_images=refs,
                        ),
                        role=_images.IMAGE_ROLE,
                    )
                )
                usage = result.usage
            except _images.ImageGenerationError as exc:
                usage = exc.usage
                raise
            finally:
                if usage is not None:
                    _send_image_event({
                        "event": "usage",
                        "model": model,
                        "input": usage.input_tokens,
                        "output": usage.output_tokens,
                        "image_input": usage.image_input_tokens,
                        "image_output": usage.image_output_tokens,
                    })
            if path:
                target = _pad_path(path)
                saved = _images.write_new_image_file(
                    result.data, target.parent, target.stem or "image", result.extension
                )
                return str(saved.resolve())
            # An image artifact of its own, like the tool's: the artifacts
            # folder is the one every host keeps and shows, where a cloud
            # pod's workspace may be a copy nothing syncs back.
            from anton.core.artifacts.staging import pad_artifact_store

            store = pad_artifact_store(os.environ, workspace=_resolved_workspace() or os.getcwd())
            stem = _images.file_stem(None, prompt)
            title = _images.image_title(None, prompt)
            artifact = store.create(
                name=title,
                description=(("Edited image: " if refs else "Generated image: ") + prompt)[:500],
                type="image",
                primary=f"{stem}.{result.extension}",
            )
            directory = store.folder_for(artifact.slug)
            try:
                # The conversation and turn this cell runs for, first in the
                # provenance, as the host's artifact tools record theirs: it is
                # how the host claims a folder that appeared during the cell.
                conversation = getattr(_cell_trace, "session_id", None)
                if conversation:
                    turn = getattr(_cell_trace, "turn_id", None)
                    store.record_turn(
                        artifact.slug,
                        conversation_id=str(conversation),
                        conversation_title=None,
                        turn_index=turn if isinstance(turn, int) else 0,
                        summary=f"Generated image: {title}",
                        files_touched=[],
                    )
                saved = _images.write_new_image_file(result.data, directory, stem, result.extension)
            except BaseException:
                # No empty image artifact left behind, as the host tool does.
                from anton.utils.nofollow import rmtree_nofollow

                with contextlib.suppress(OSError, ValueError):
                    root, _folder = store.root_for(artifact.slug)
                    rmtree_nofollow(root, directory)
                raise
            return str(saved.resolve())


        def _send_video_event(record):
            with _wire_lock:
                _real_stdout.write(VIDEO_MARKER + " " + json.dumps(record) + "\n")
                _real_stdout.flush()

        def generate_video(prompt, *, seconds=None, ratio=None, mode="new", reference_images=None,
                           reference_videos=None, reference_audios=None, previous_video=None,
                           moderation=None, resolution=None, path=None, timeout=None):
            """Generate one video clip with the configured video model, save it, return its path.

            ``seconds`` 4-30; ``ratio`` 16:9, 9:16, 4:3, 3:4, 1:1 or 21:9 (720p,
            24 fps, H.264 with audio). Left out, ``seconds``, ``ratio``,
            ``resolution`` and ``moderation`` take the provider's defaults (10 s, 16:9, 720p).
            ``mode``: "new"; "continue" with ``previous_video`` (the clip returned
            is only the new part); "edit" with ``reference_videos``. References
            are files (project-relative, absolute or in an artifact folder) or
            https URLs, sent as given; the prompt tags them @Image1, @Video1,
            @Audio1 in order. Saved to ``path`` (.mp4) or as an artifact of its
            own. Polls for up to ``timeout`` seconds (a clip takes 1-4 minutes); by
            default until 60 s before the cell's own time limit, so a slow job is
            reported (it may still finish and be billed) rather than the cell killed.
            Raises with a message to relay (a rejection carries the provider's
            own words); refused before any request when the turn's clips or
            seconds are used up.
            """
            import logging as _logging

            from anton.core.llm import images as _images
            from anton.core.llm import videos as _videos

            # Each poll would otherwise log a request line into the cell's output.
            _logging.getLogger("httpx2").setLevel(_logging.WARNING)
            if _scratchpad_provider_name not in ("openai", "openai-compatible") or not _images.is_mindshub_endpoint(
                _llm_flavor, _llm_base_url
            ):
                raise RuntimeError("generate_video() needs a MindsHub connection for this scratchpad's model.")
            if os.environ.get(WEB_SEARCH_ENV) == "off":
                raise RuntimeError(
                    "generate_video() is off because your organization has zero data retention, "
                    "which video generation is not covered by."
                )
            model = (os.environ.get(VIDEO_MODEL_ENV) or "").strip()
            if not model or _cell_videos["clips"] is None:
                raise RuntimeError(
                    "generate_video() is not available in this conversation: no video model is set in Settings."
                )
            # What the call leaves out goes unsent, for the API's defaults; the allowance
            # counts a length left out as the API's default.
            seconds = None if seconds is None else _videos.normalize_seconds(seconds)
            ratio = None if ratio is None else _videos.normalize_ratio(ratio)
            counted = seconds if seconds is not None else _videos.API_DEFAULT_SECONDS

            def _ref(value, kind):
                text = os.fspath(value) if isinstance(value, os.PathLike) else str(value)
                if text.startswith(("https://", "http://")):
                    return text
                return _videos.data_uri(_pad_path(text), kind=kind)

            def _many(values):
                if values is None:
                    return []
                return [values] if isinstance(values, (str, os.PathLike)) else list(values)

            body = _videos.build_request(
                model=model,
                prompt=prompt,
                seconds=seconds,
                ratio=ratio,
                mode=mode,
                reference_images=[_ref(v, "image") for v in _many(reference_images)],
                reference_videos=[_ref(v, "video") for v in _many(reference_videos)],
                reference_audios=[_ref(v, "audio") for v in _many(reference_audios)],
                previous_video=_ref(previous_video, "video") if previous_video else None,
                moderation=moderation,
                resolution=resolution,
            )
            target = _writable_target(path, "generate_video", (".mp4",)) if path else None
            # Reserved before the request and kept once the provider accepts the
            # job (it may bill from then on); released if it never does.
            with _cell_videos_lock:
                clips_left, seconds_left = _cell_videos["clips"] or 0, _cell_videos["seconds"] or 0
                if clips_left < 1 or seconds_left < counted:
                    why = (
                        "this turn reached its spend limit" if _cell_videos["spend_limit"]
                        else f"this turn has {clips_left} clip(s) and {seconds_left} s of video left "
                        "(ANTON_MAX_VIDEO_CLIPS_PER_TURN / ANTON_MAX_VIDEO_SECONDS_PER_TURN)"
                    )
                    raise RuntimeError(
                        f"generate_video() refused: {why}, so no request was sent. Use the clips made so far, "
                        "shorten the clip, or ask the user before making more."
                    )
                _cell_videos["clips"] = clips_left - 1
                _cell_videos["seconds"] = seconds_left - counted
            if timeout is None:
                cell = _cell_videos.get("cell_seconds") or 900
                timeout = max(30, cell - 60)
            accepted = {"done": False}

            def _on_accepted(job):
                accepted["done"] = True
                _send_video_event({"event": "sent", "seconds": counted})

            def _on_poll(status):
                pct = status.get("progress")
                progress(f"video {status.get('status', '?')}" + (f" {pct}%" if isinstance(pct, (int, float)) else ""))

            try:
                result = _videos.generate_video(
                    body,
                    base_url=_llm_base_url,
                    api_key=_current_llm_api_key() or _llm_provider_kwargs.get("api_key"),
                    verify=_llm_ssl_verify,
                    timeout=float(timeout),
                    on_accepted=_on_accepted,
                    on_poll=_on_poll,
                )
            except BaseException:
                if not accepted["done"]:
                    with _cell_videos_lock:
                        _cell_videos["clips"] = (_cell_videos["clips"] or 0) + 1
                        _cell_videos["seconds"] = (_cell_videos["seconds"] or 0) + counted
                raise
            return _save_generated(result.data, target or _new_artifact_file(prompt, ".mp4", "Generated video"))

        def _new_artifact_file(prompt, suffix, what):
            """The primary file's path in a new `mixed` artifact of its own, recorded on this turn."""
            from pathlib import Path

            from anton.core.artifacts.staging import pad_artifact_store
            from anton.core.llm import images as _images

            store = pad_artifact_store(os.environ, workspace=_resolved_workspace() or os.getcwd())
            stem, title = _images.file_stem(None, prompt), _images.image_title(None, prompt)
            artifact = store.create(
                name=title,
                description=(f"{what}: " + prompt)[:500],
                type="mixed",
                primary=f"{stem}{suffix}",
            )
            conversation = getattr(_cell_trace, "session_id", None)
            if conversation:
                turn = getattr(_cell_trace, "turn_id", None)
                store.record_turn(
                    artifact.slug, conversation_id=str(conversation), conversation_title=None,
                    turn_index=turn if isinstance(turn, int) else 0, summary=f"{what}: {title}",
                    files_touched=[],
                )
            return Path(store.folder_for(artifact.slug)) / f"{stem}{suffix}"

        def _save_generated(data, target):
            """Write ``data`` to ``target`` (a taken name gets "-2", "-3", ...) and return its absolute path."""
            target.parent.mkdir(parents=True, exist_ok=True)
            n, final = 2, target
            while final.exists():
                final = target.with_name(f"{target.stem}-{n}{target.suffix}")
                n += 1
            final.write_bytes(data)
            return str(final.resolve())

        def _writable_target(path, helper, suffixes):
            """``path`` mapped like the other helpers' paths, refused outside the workspace and the
            artifact folders, with an extension other than ``suffixes``, or in a read-only folder."""
            from anton.core.artifacts.staging import folder_is_read_only

            target = _pad_path(path)
            if target.suffix.lower() not in suffixes:
                raise ValueError(f"{helper}() saves {'/'.join(suffixes)}; pass a path ending in one of them")
            roots = [r for r in (_resolved_workspace() or os.getcwd(), os.environ.get(ARTIFACTS_ROOT_ENV),
                                 os.environ.get(ARTIFACTS_STAGING_ENV)) if r]
            real = os.path.realpath(target)
            if not any(real == os.path.realpath(r) or real.startswith(os.path.realpath(r) + os.sep) for r in roots):
                raise ValueError(f"{helper}() saves inside the project or its artifacts only, not {target}")
            parent = target.parent
            while not parent.exists() and parent != parent.parent:
                parent = parent.parent
            if folder_is_read_only(parent):
                raise RuntimeError(f"{helper}() refused: {parent} is read-only for you in this turn, so no "
                                   "request was sent. Nothing was written.")
            return target

        def _send_audio_event(kind):
            with _wire_lock:
                _real_stdout.write(AUDIO_MARKER + " " + json.dumps({"event": "sent", "kind": kind}) + "\n")
                _real_stdout.flush()

        def _audio_call(kind, helper, body_args, path, label):
            """One audio call: gate, reserve one of the turn's calls, request, save. Returns the path."""
            from anton.core.llm import audio as _audio
            from anton.core.llm import images as _images

            if _scratchpad_provider_name not in ("openai", "openai-compatible") or not _images.is_mindshub_endpoint(
                _llm_flavor, _llm_base_url
            ):
                raise RuntimeError(f"{helper}() needs a MindsHub connection for this scratchpad's model.")
            if os.environ.get(WEB_SEARCH_ENV) == "off":
                raise RuntimeError(f"{helper}() is off because your organization has zero data retention, "
                                   "which generated audio is not covered by.")
            profile = _audio.profile_from_env(os.environ)
            model = profile.get(_audio.KINDS[kind][0])
            if not model or _cell_audio["calls"] is None:
                raise RuntimeError(f"{helper}() is not available in this conversation: its model is not set in "
                                   "Settings. Use the built-in synth instead.")
            if kind == "voiceover" and not body_args.get("voice"):
                body_args["voice"] = profile.get("voiceover_voice")
            body = _audio.build_request(kind, model=model, **body_args)
            target = _writable_target(path, helper, _audio.SUFFIXES) if path else None
            with _cell_audio_lock:
                left = _cell_audio["calls"] or 0
                if left < 1:
                    why = ("this turn reached its spend limit" if _cell_audio["spend_limit"]
                           else "this turn's audio calls are used up (ANTON_MAX_AUDIO_CALLS_PER_TURN)")
                    raise RuntimeError(f"{helper}() refused: {why}, so no request was sent. Use what was made, "
                                       "the built-in synth, or ask the user before making more.")
                _cell_audio["calls"] = left - 1
            try:
                data = _audio.generate_audio(
                    kind, body, base_url=_llm_base_url,
                    api_key=_current_llm_api_key() or _llm_provider_kwargs.get("api_key"),
                    verify=_llm_ssl_verify, timeout=float(max(30, (_cell_audio["cell_seconds"] or 300) - 30)),
                )
            except BaseException as exc:
                # Refunded only when nothing was sent or the provider clearly refused;
                # otherwise MindsHub keeps the charge reserved, so the call stays spent.
                if isinstance(exc, _audio.AudioGenerationError) and not exc.billed:
                    with _cell_audio_lock:
                        _cell_audio["calls"] = (_cell_audio["calls"] or 0) + 1
                else:
                    _send_audio_event(kind)
                raise
            _send_audio_event(kind)
            suffix = _audio.audio_suffix(data)
            if target is None:
                target = _new_artifact_file(body.get("prompt") or body.get("input"), suffix, label)
            return _save_generated(data, target.with_suffix(suffix))

        def generate_music(prompt, seconds, *, instrumental=True, path=None):
            """Generate one music track with the configured music model, save it, return its path.

            ``prompt`` describes mood, genre, tempo and instruments (never an artist
            or a song); ``seconds`` 3-90 (longer times out). Saved to ``path``
            (.mp3/.wav/.ogg/.flac, in the project or an artifact folder; the extension
            follows what the provider sent) or as an artifact of its own. Raises with a message to
            relay; refused before any request once the turn's audio calls are used up.
            """
            return _audio_call("music", "generate_music",
                               {"prompt": prompt, "seconds": seconds, "instrumental": instrumental},
                               path, "Generated music")

        def generate_sfx(prompt, seconds, *, path=None):
            """Generate one sound effect (``seconds`` 0.5-30) with the configured model; saved like generate_music()."""
            return _audio_call("sfx", "generate_sfx", {"prompt": prompt, "seconds": seconds}, path,
                               "Generated sound effect")

        def speak(text, voice=None, *, path=None, speed=None):
            """Speak ``text`` (at most 1000 characters: one line or two of a script) with the configured
            voice-over model, save it, return its path. ``voice`` is an id from list_voices(), else the
            person's default voice; ``speed`` 0.7-1.2. Saved like generate_music()."""
            return _audio_call("voiceover", "speak", {"text": text, "voice": voice, "speed": speed}, path,
                               "Voice-over")

        _voices_cache = []

        def list_voices():
            """The voices speak() takes: [{id, name, description, language, preview_url}]. Free; cached."""
            from anton.core.llm import audio as _audio

            if _cell_audio["calls"] is None or not _audio.profile_from_env(os.environ).get("audio_voiceover_model"):
                raise RuntimeError("list_voices() is not available in this conversation: no voice-over model is set.")
            if not _voices_cache:
                _voices_cache.extend(_audio.list_voices(
                    base_url=_llm_base_url, api_key=_current_llm_api_key() or _llm_provider_kwargs.get("api_key"),
                    verify=_llm_ssl_verify,
                ))
            return [dict(v) for v in _voices_cache]

        _inject_helper("get_llm", get_llm)
        _inject_helper("agentic_loop", agentic_loop)
        _inject_helper("generate_image", generate_image)
        _inject_helper("generate_video", generate_video)
        _inject_helper("generate_music", generate_music)
        _inject_helper("generate_sfx", generate_sfx)
        _inject_helper("speak", speak)
        _inject_helper("list_voices", list_voices)
        # A stub rather than no name: a NameError would read as a missing package.
        if os.environ.get(INTERNET_RESEARCH_ENV) == "off":
            _web_search_helper = _web_search_off
        elif os.environ.get(WEB_SEARCH_ENV) == "off":
            _web_search_helper = _web_search_zdr_off
        else:
            _web_search_helper = web_search
        _inject_helper("web_search", _web_search_helper)

        from anton.core.llm import jev as _jev
        from anton.core.llm.endpoints import ENDPOINT_MINDSHUB, classify_base_url
        from anton.core.llm.tracing import JEV_CALL_ROLE

        # Jev is served by the MindsHub gateway only.
        _jev_ready = _scratchpad_provider_name in (
            "openai", "openai-compatible"
        ) and classify_base_url(_llm_base_url or "") == ENDPOINT_MINDSHUB
        # One budget for the whole pad, shared by concurrent calls.
        _jev_pacer = _jev.Pacer(_jev.CLASSIFY_PER_MINUTE)
        _JEV_PROGRESS_INTERVAL = 10.0
        _JEV_OFF = (
            "classify() and classify_yes_no() need the MindsHub gateway, and this "
            "session's model runs elsewhere. Label the texts with get_llm() instead, "
            "many texts per generate_object call."
        )

        def _run_decisions(texts, question):
            # list() would split a str into characters and a dict into its keys.
            if isinstance(texts, (str, bytes, dict)):
                raise TypeError(
                    "texts must be a list of texts, not a single "
                    f"{type(texts).__name__}: wrap one text in a list, such as [text]"
                )
            items = list(texts)
            if any(not isinstance(item, (str, dict)) for item in items):
                raise TypeError("each text must be a str (or a dict of fields)")
            if not items:
                return []
            api_key = _current_llm_api_key() or _llm_provider_kwargs.get("api_key")
            if not api_key:
                raise RuntimeError("No MindsHub key is available to this scratchpad.")

            async def run():
                trace_token = set_trace_context(_cell_trace)
                try:
                    with call_role(JEV_CALL_ROLE):
                        headers = _jev.detach_conversation(_llm_provider.trace_headers())
                finally:
                    reset_trace_context(trace_token)
                import time

                last = [time.monotonic()]

                def on_progress(done, total):
                    now = time.monotonic()
                    if now - last[0] >= _JEV_PROGRESS_INTERVAL:
                        last[0] = now
                        progress(f"Classified {done}/{total}")

                import httpx2

                async with httpx2.AsyncClient(
                    timeout=_jev.CLASSIFY_TIMEOUT_S, verify=_llm_ssl_verify
                ) as client:
                    return await _jev.decide_many(
                        items,
                        question,
                        base_url=_llm_base_url,
                        api_key=api_key,
                        pacer=_jev_pacer,
                        headers=headers,
                        client=client,
                        on_progress=on_progress,
                    )

            return _llm_asyncio.run(run())

        def classify(texts, categories, *, question="Which category does this text belong to?"):
            """Label each text with exactly one of ``categories``, using Jev.

            ``texts``: a list of strings (or dicts of fields). ``categories``: a
            list of names, or a dict of name -> description. Returns one dict per
            text, in order: {"label", "p", "probabilities"}; on a failed item
            "label" is None and "error" says why. Texts go out in batches of up to
            about 200 per request, each judged on its own.
            """
            built = _jev.choice_question(categories, question)
            return [_jev.choice_result(d) for d in _run_decisions(texts, built)]

        def classify_yes_no(texts, question, *, yes=None, no=None):
            """Answer one yes/no ``question`` about each text, using Jev.

            ``yes`` / ``no`` optionally describe each outcome. Returns one dict per
            text, in order: {"yes", "p_yes"}; on a failed item "yes" is None and
            "error" says why. Batched like classify().
            """
            built = _jev.yes_no_question(question, yes=yes, no=no)
            return [_jev.yes_no_result(d) for d in _run_decisions(texts, built)]

        def _classify_off(*args, **kwargs):
            raise RuntimeError(_JEV_OFF)

        def _classify_turned_off(*args, **kwargs):
            raise RuntimeError(
                "classify() and classify_yes_no() are turned off for this session. Label the "
                "texts with get_llm() instead, many texts per generate_object call."
            )

        if os.environ.get(CLASSIFY_ENV) == "off":
            _classify_helper = _classify_yes_no_helper = _classify_turned_off
        elif _jev_ready:
            _classify_helper, _classify_yes_no_helper = classify, classify_yes_no
        else:
            _classify_helper = _classify_yes_no_helper = _classify_off

        # Only for a pad that uses Jev: _llm_base_url exists for openai-compatible
        # providers alone, so an Anthropic pad must not reach it.
        if _classify_helper is classify:
            import logging

            _jev_url_prefix = f"{(_llm_base_url or '').rstrip('/')}/decisions"

            class _DropDecisionRequestLogs(logging.Filter):
                """Drop httpx2's per-request INFO line for decision calls.

                The pad captures INFO logs into the cell output, where a long
                labelling run would add one line per request.
                """

                def filter(self, record):
                    args = record.args if isinstance(record.args, tuple) else ()
                    return not (
                        str(record.msg).startswith("HTTP Request")
                        and len(args) > 1
                        and str(args[1]).startswith(_jev_url_prefix)
                    )

            logging.getLogger("httpx2").addFilter(_DropDecisionRequestLogs())

        _inject_helper("classify", _classify_helper)
        _inject_helper("classify_yes_no", _classify_yes_no_helper)
    except Exception:
        pass  # LLM not available — not fatal (e.g. anthropic not installed)

# --- Inject the legacy Minds helper only for desktop, never cloud turns ---
_cloud_turn = os.environ.get("ANTON_CLOUD_TURN", "") == "1"
_minds_datasource = os.environ.get("ANTON_MINDS_DATASOURCE", "")
_minds_api_key = os.environ.get("ANTON_MINDS_API_KEY", "")
_minds_url = os.environ.get("ANTON_MINDS_URL", "")
_minds_engine = os.environ.get("ANTON_MINDS_DATASOURCE_ENGINE", "")
if not _cloud_turn and _minds_datasource and _minds_api_key and _minds_url:
    try:
        import ssl as _minds_ssl
        import urllib.request as _minds_urllib

        _minds_ssl_verify = (
            os.environ.get("ANTON_MINDS_SSL_VERIFY", "true").lower() != "false"
        )

        def query_minds_data(query, datasource=None):
            """Query a Minds datasource with SQL. Returns dict with type, data, column_names, error_message."""
            ds = datasource or _minds_datasource
            url = f"{_minds_url}/api/v1/datasources/{ds}/query"
            payload = json.dumps({"query": query, "native_query": True}).encode()

            req = _minds_urllib.Request(url, data=payload, method="POST")
            req.add_header("Authorization", f"Bearer {_minds_api_key}")
            req.add_header("Content-Type", "application/json")
            req.add_header("Accept", "application/json")
            req.add_header(
                "User-Agent",
                "Mozilla/5.0 (compatible; Anton/1.0; +https://github.com/mindsdb/anton)",
            )
            req.add_header("Accept-Language", "en-US,en;q=0.9")
            req.add_header("Accept-Encoding", "identity")
            req.add_header("Connection", "keep-alive")

            ctx = None
            if not _minds_ssl_verify:
                ctx = _minds_ssl.create_default_context()
                ctx.check_hostname = False
                ctx.verify_mode = _minds_ssl.CERT_NONE

            try:
                with _minds_urllib.urlopen(req, context=ctx, timeout=60) as resp:
                    parsed = json.loads(resp.read().decode())
                    namespace.setdefault(EXPLAINABILITY_QUERIES_NAME, []).append({
                        "datasource": ds,
                        "sql": query,
                        "engine": _minds_engine or None,
                        "status": "ok",
                        "error_message": None,
                    })
                    return parsed
            except _minds_urllib.HTTPError as e:
                body = ""
                try:
                    body = e.read().decode()
                except Exception:
                    pass
                namespace.setdefault(EXPLAINABILITY_QUERIES_NAME, []).append({
                    "datasource": ds,
                    "sql": query,
                    "engine": _minds_engine or None,
                    "status": "error",
                    "error_message": f"HTTP {e.code}: {body or e.reason}",
                })
                return {
                    "type": "error",
                    "data": None,
                    "column_names": None,
                    "error_message": f"HTTP {e.code}: {body or e.reason}",
                }
            except Exception as e:
                namespace.setdefault(EXPLAINABILITY_QUERIES_NAME, []).append({
                    "datasource": ds,
                    "sql": query,
                    "engine": _minds_engine or None,
                    "status": "error",
                    "error_message": str(e),
                })
                return {
                    "type": "error",
                    "data": None,
                    "column_names": None,
                    "error_message": str(e),
                }

        _inject_helper("query_minds_data", query_minds_data)
    except Exception:
        pass  # Minds query not available — not fatal

# --- Inject the typed, turn-key-bound cloud helper ---
if _cloud_turn and os.environ.get("ANTON_CLOUD_DATASOURCE_CONNECTIONS"):
    try:
        import http.client as _cloud_http
        import ssl as _cloud_ssl
        import urllib.parse as _cloud_parse

        # The gateway is on the inference host this child already calls, with
        # the same turn key. Never the ANTON_OPENAI_* fallbacks get_llm reads.
        _cloud_gateway_url = os.environ.get("OPENAI_BASE_URL", "").strip().rstrip("/")
        _cloud_turn_key = os.environ.get("OPENAI_API_KEY", "")
        _cloud_correlation_id = os.environ.get("ANTON_CLOUD_DATASOURCE_CORRELATION_ID", "")
        _cloud_refs = json.loads(os.environ["ANTON_CLOUD_DATASOURCE_CONNECTIONS"])
        _cloud_versions = {
            int(ref["connection_id"]): int(ref["credential_version"])
            for ref in _cloud_refs
            if isinstance(ref, dict)
        }
        # The gateway's closed vocabulary. A body naming anything else, however
        # well shaped, is not relayed: an error code must not become a channel
        # into the agent's context.
        _cloud_gateway_codes = frozenset({
            "unauthorized", "gateway_disabled", "invalid_request", "invalid_connection",
            "adapter_unavailable", "timed_out", "execution_failed", "authorization_unavailable",
            "capability_denied", "capability_conflict", "concurrency_limited",
            "connection_busy", "access_removed",
            "authentication_failed", "connection_failed", "destination_forbidden",
            "insufficient_privileges", "operation_refused", "parameters_too_large",
            "query_too_large", "tls_failed", "unsupported_server",
        })

        def _gateway_refusal(body):
            """The agent's error for a refused operation: {'type': 'error', 'error_code'}
            with the gateway's own code when the body carries one of its codes, plus
            'retry_after' (whole seconds, 1 to 60) when a connection_busy body gives
            one. Any other body, including a proxy's page, is an outage to the agent."""
            unavailable = {"type": "error", "error_code": "datasource_unavailable"}
            try:
                error = json.loads(body.decode("utf-8")) if len(body) <= 65_536 else None
            except ValueError:
                return unavailable
            code = error.get("code") if isinstance(error, dict) else None
            if not isinstance(code, str) or code not in _cloud_gateway_codes:
                return unavailable
            refusal = {"type": "error", "error_code": code}
            retry_after = error.get("retry_after")
            # type(), not isinstance(): a JSON true must not pass as one second.
            if code == "connection_busy" and type(retry_after) is int and 1 <= retry_after <= 60:
                refusal["retry_after"] = retry_after
            return refusal

        def _gateway_base_is_safe():
            """Whether the turn key may go to the configured inference base: https,
            a host, no user info, exactly the /v1 path, no query or fragment."""
            parsed_url = _cloud_parse.urlsplit(_cloud_gateway_url)
            return not (
                parsed_url.scheme != "https"
                or not parsed_url.hostname
                or parsed_url.username is not None
                or parsed_url.password is not None
                or parsed_url.path != "/v1"
                or parsed_url.query
                or parsed_url.fragment
            )

        def _post_execute(payload):
            """One POST over a verified TLS connection. http.client never follows
            a redirect, so the bearer cannot be replayed to wherever a response
            points; a 3xx is just a failed status to the caller."""
            parsed = _cloud_parse.urlsplit(_cloud_gateway_url)
            connection = _cloud_http.HTTPSConnection(
                parsed.hostname, parsed.port or 443, timeout=30, context=_cloud_ssl.create_default_context()
            )
            try:
                connection.request(
                    "POST",
                    "/v1/datasources/execute",
                    body=payload,
                    headers={
                        "Authorization": f"Bearer {_cloud_turn_key}",
                        "Content-Type": "application/json",
                        "Accept": "application/json",
                    },
                )
                response = connection.getresponse()
                return response.status, response.read(8_388_609)
            finally:
                connection.close()

        def _echoes_the_request(result, connection_id, operation):
            """Whether a gateway result names this exact request: protocol 1, the
            operation sent ('query' or 'schema'), the connection and its credential
            version, each with the exact type, so True never passes for 1."""
            expected = {
                "protocol_version": 1,
                "operation": operation,
                "connection_id": connection_id,
                "credential_version": _cloud_versions[connection_id],
            }
            return all(
                type(result.get(key)) is type(value) and result.get(key) == value for key, value in expected.items()
            )

        def _checked_result(status, body, connection_id, operation):
            """The agent's answer for one gateway reply to an operation on connection_id.

            Input: the HTTP status, the body read, cut at one byte past the limit,
            and the operation sent ('query' or 'schema'). Output: the rows as
            {'type': operation, ...} only when the body
            echoes this binding and stays inside every bound; otherwise
            {'type': 'error', 'error_code'} with no text from the body, plus
            'retry_after' for a busy connection. Raises ValueError on a body that
            is not JSON, which the caller maps.
            """
            if status != 200:
                return _gateway_refusal(body)
            if len(body) > 8_388_608:
                return {"type": "error", "error_code": "result_too_large"}
            result = json.loads(body.decode("utf-8"))
            if not isinstance(result, dict):
                return {"type": "error", "error_code": "invalid_datasource_response"}
            # A result that does not echo this exact binding is not this request's answer.
            if not _echoes_the_request(result, connection_id, operation):
                return {"type": "error", "error_code": "datasource_unavailable"}
            rows = result.get("rows")
            columns = result.get("columns")
            truncated = result.get("truncated", False)
            truncation_reason = result.get("truncation_reason")
            if not isinstance(rows, list) or not isinstance(columns, list) or not isinstance(truncated, bool):
                return {"type": "error", "error_code": "invalid_datasource_response"}
            if truncation_reason is not None and not (
                isinstance(truncation_reason, str) and len(truncation_reason) <= 256
            ):
                return {"type": "error", "error_code": "invalid_datasource_response"}
            if len(rows) > 10_000:
                return {"type": "error", "error_code": "result_too_large"}
            if len(columns) > 256:
                return {"type": "error", "error_code": "result_too_large"}
            for column in columns:
                if len(json.dumps(column).encode("utf-8")) > 262_144:
                    return {"type": "error", "error_code": "result_too_large"}
            for row in rows:
                if not isinstance(row, list):
                    return {"type": "error", "error_code": "invalid_datasource_response"}
                if len(row) > 256:
                    return {"type": "error", "error_code": "result_too_large"}
                for value in row:
                    if len(json.dumps(value).encode("utf-8")) > 262_144:
                        return {"type": "error", "error_code": "result_too_large"}
            return {
                "type": operation,
                "columns": columns,
                "data": rows,
                "truncated": truncated,
                "truncation_reason": truncation_reason,
            }

        def query_minds_data(connection_id, sql, parameters=None):
            """Execute one typed, read-only datasource operation for this turn."""
            try:
                if (
                    isinstance(connection_id, bool)
                    or not isinstance(connection_id, int)
                    or connection_id not in _cloud_versions
                    or not isinstance(sql, str)
                    or not sql.strip()
                ):
                    return {"type": "error", "error_code": "invalid_datasource_request"}
                if parameters is None:
                    parameters = {}
                if not isinstance(parameters, dict):
                    return {"type": "error", "error_code": "invalid_datasource_request"}
                if len(sql.encode("utf-8")) > 65_536:
                    return {"type": "error", "error_code": "query_too_large"}
                try:
                    parameters_size = len(json.dumps(parameters, separators=(",", ":")).encode("utf-8"))
                except (TypeError, ValueError):
                    return {"type": "error", "error_code": "invalid_datasource_request"}
                if parameters_size > 262_144:
                    return {"type": "error", "error_code": "parameters_too_large"}
                if not _gateway_base_is_safe():
                    return {"type": "error", "error_code": "gateway_unavailable"}
                payload = json.dumps(
                    {
                        "protocol_version": 1,
                        "connection_id": connection_id,
                        "credential_version": _cloud_versions[connection_id],
                        "correlation_id": _cloud_correlation_id,
                        "operation": {"kind": "query", "sql": sql, "parameters": parameters},
                    },
                    separators=(",", ":"),
                ).encode("utf-8")
                status, body = _post_execute(payload)
                return _checked_result(status, body, connection_id, "query")
            except (_cloud_http.HTTPException, TimeoutError, ValueError, OSError):
                return {"type": "error", "error_code": "datasource_unavailable"}

        def _is_listing_target(name):
            """Whether a schema or table name may be sent: None, or a string of 1 to
            255 characters that is not only whitespace. Never stripped: the gateway
            matches names exactly."""
            return name is None or (isinstance(name, str) and 0 < len(name) <= 255 and bool(name.strip()))

        def list_minds_schema(connection_id, schema=None, table=None):
            """List what a turn connection holds: its schemas; with schema, that
            schema's tables and views; with schema and table, that table's columns.
            Returns {'type': 'schema', 'columns', 'data', 'truncated',
            'truncation_reason'} or {'type': 'error', 'error_code'}."""
            try:
                if (
                    isinstance(connection_id, bool)
                    or not isinstance(connection_id, int)
                    or connection_id not in _cloud_versions
                    or not _is_listing_target(schema)
                    or not _is_listing_target(table)
                    or (table is not None and schema is None)
                ):
                    return {"type": "error", "error_code": "invalid_datasource_request"}
                if not _gateway_base_is_safe():
                    return {"type": "error", "error_code": "gateway_unavailable"}
                operation = {"kind": "schema"}
                if schema is not None:
                    operation["schema"] = schema
                if table is not None:
                    operation["table"] = table
                payload = json.dumps(
                    {
                        "protocol_version": 1,
                        "connection_id": connection_id,
                        "credential_version": _cloud_versions[connection_id],
                        "correlation_id": _cloud_correlation_id,
                        "operation": operation,
                    },
                    separators=(",", ":"),
                ).encode("utf-8")
                status, body = _post_execute(payload)
                return _checked_result(status, body, connection_id, "schema")
            except (_cloud_http.HTTPException, TimeoutError, ValueError, OSError):
                return {"type": "error", "error_code": "datasource_unavailable"}

        _inject_helper("query_minds_data", query_minds_data)
        _inject_helper("list_minds_schema", list_minds_schema)
    except (KeyError, TypeError, ValueError) as exc:
        # The prompt still advertises the helpers, so say on the controller's
        # stderr why the agent will meet a NameError instead of them.
        print(f"cloud datasource helper not injected: malformed connection references ({type(exc).__name__})",
              file=sys.stderr)

# --- Inject the turn-key-bound custom API helper ---
if _cloud_turn and os.environ.get("ANTON_CLOUD_CUSTOM_API_CONNECTIONS"):
    try:
        import base64 as _custom_base64
        import http.client as _custom_http
        import ssl as _custom_ssl
        import urllib.parse as _custom_parse

        # The gateway is on the inference host this child already calls, with the
        # same turn key. Never the ANTON_OPENAI_* fallbacks get_llm reads.
        _custom_gateway_url = os.environ.get("OPENAI_BASE_URL", "").strip().rstrip("/")
        _custom_turn_key = os.environ.get("OPENAI_API_KEY", "")
        _custom_correlation_id = os.environ.get("ANTON_CLOUD_CUSTOM_API_CORRELATION_ID", "")
        _custom_versions = {
            int(ref["connection_id"]): int(ref["credential_version"])
            for ref in json.loads(os.environ["ANTON_CLOUD_CUSTOM_API_CONNECTIONS"])
            if isinstance(ref, dict)
        }
        # The gateway's closed vocabulary (mindshub_inference's
        # docs/contracts/custom-api-request-v1.json). A body naming anything
        # else is not relayed: an error code must not become a channel into the
        # agent's context.
        _custom_gateway_codes = frozenset({
            "unauthorized", "gateway_disabled", "invalid_request", "invalid_connection",
            "authorization_unavailable", "destination_forbidden", "redirect_refused",
            "encoding_refused", "timed_out", "response_too_large", "rate_limited",
            "upstream_unavailable",
        })
        # The gateway's fixed 422 details that name what to fix. Only an exact
        # match adds a part; the detail text itself is never relayed.
        _custom_refused_parts = {
            "Custom API request path is not allowed.": "path",
            "Custom API request query is not allowed.": "query",
            "Custom API request headers is not allowed.": "headers",
            "Custom API request may not carry the turn key.": "turn_key",
        }
        _custom_media_types = frozenset({
            "application/json", "text/plain", "text/csv", "text/html", "application/xml",
            "application/pdf", "application/octet-stream",
        })
        _custom_answer_keys = frozenset({
            "protocol_version", "connection_id", "credential_version", "status", "headers",
            "body", "body_encoding",
        })
        # A 1 MiB answer JSON-escaped is at most about 6 MiB.
        _custom_read_cap = 8_388_608

        def _custom_error(code, part=None):
            """The helper's error result, with the part to fix when the gateway named one."""
            error = {"type": "error", "error_code": code}
            if part is not None:
                error["part"] = part
            return error

        def _custom_query_pairs(query):
            """``query`` as the wire's [name, value] string pairs, or None when it cannot be sent.

            A dict or a list of 2-item pairs; names are text, values text or
            numbers (sent as Python writes them), never booleans.
            """
            if query is None:
                return []
            if isinstance(query, dict):
                items = list(query.items())
            elif isinstance(query, (list, tuple)):
                items = []
                for pair in query:
                    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                        return None
                    items.append(tuple(pair))
            else:
                return None
            pairs = []
            for name, value in items:
                if not isinstance(name, str) or isinstance(value, bool):
                    return None
                if isinstance(value, str):
                    pairs.append([name, value])
                elif isinstance(value, (int, float)):
                    try:
                        pairs.append([name, str(value)])
                    except ValueError:
                        # An int past Python's digit limit has no text form to send.
                        return None
                else:
                    return None
            return pairs

        def _custom_post(payload):
            """One POST over a verified TLS connection. http.client never follows
            a redirect, so the bearer cannot be replayed to wherever a response
            points; a 3xx is just a failed status to the caller."""
            parsed = _custom_parse.urlsplit(_custom_gateway_url)
            connection = _custom_http.HTTPSConnection(
                parsed.hostname, parsed.port or 443, timeout=30, context=_custom_ssl.create_default_context()
            )
            try:
                connection.request(
                    "POST",
                    "/v1/datasources/custom-api/request",
                    body=payload,
                    headers={
                        "Authorization": f"Bearer {_custom_turn_key}",
                        "Content-Type": "application/json",
                        "Accept": "application/json",
                    },
                )
                response = connection.getresponse()
                return response.status, response.read(_custom_read_cap + 1)
            finally:
                connection.close()

        def _custom_refusal(body):
            """The gateway's own code (and part) from a refusal body; any other body is an outage."""
            try:
                error = json.loads(body.decode("utf-8")) if len(body) <= 65_536 else None
            except (ValueError, RecursionError):
                return _custom_error("custom_api_unavailable")
            code = error.get("code") if isinstance(error, dict) else None
            if not isinstance(code, str) or code not in _custom_gateway_codes:
                return _custom_error("custom_api_unavailable")
            detail = error.get("detail")
            part = _custom_refused_parts.get(detail) if code == "invalid_request" and isinstance(detail, str) else None
            return _custom_error(code, part)

        def _custom_answer(body, connection_id):
            """The result for the gateway's 200, or invalid_custom_api_response when it is not the contract's answer."""
            invalid = _custom_error("invalid_custom_api_response")
            try:
                answer = json.loads(body.decode("utf-8"))
            except (ValueError, RecursionError):
                return invalid
            if not isinstance(answer, dict) or set(answer) != _custom_answer_keys:
                return invalid
            expected = {
                "protocol_version": 1,
                "connection_id": connection_id,
                "credential_version": _custom_versions[connection_id],
            }
            # A result that does not echo this exact binding is not this call's answer.
            if not all(type(answer[key]) is type(value) and answer[key] == value for key, value in expected.items()):
                return invalid
            status, headers = answer["status"], answer["headers"]
            body_text, encoding = answer["body"], answer["body_encoding"]
            if type(status) is not int or not 100 <= status <= 999:
                return invalid
            if not isinstance(headers, dict) or set(headers) - {"content-type"}:
                return invalid
            if headers and (
                not isinstance(headers["content-type"], str) or headers["content-type"] not in _custom_media_types
            ):
                return invalid
            if not isinstance(body_text, str) or encoding not in ("text", "base64"):
                return invalid
            if encoding == "base64":
                try:
                    _custom_base64.b64decode(body_text, validate=True)
                except ValueError:
                    return invalid
            return {
                "type": "response",
                "status": status,
                "headers": dict(headers),
                "body": body_text,
                "body_encoding": encoding,
            }

        def call_minds_api(connection_id, path, query=None, headers=None):
            """Call a custom API connection of this turn with one GET, through the gateway.

            The gateway adds the credentials and the address the user saved;
            this turn holds neither. Returns {'type': 'response', 'status',
            'headers', 'body', 'body_encoding'} or {'type': 'error',
            'error_code'[, 'part']}.
            """
            try:
                if (
                    isinstance(connection_id, bool)
                    or not isinstance(connection_id, int)
                    or connection_id not in _custom_versions
                    or not isinstance(path, str)
                    or not path.startswith("/")
                ):
                    return _custom_error("invalid_custom_api_request")
                pairs = _custom_query_pairs(query)
                if pairs is None:
                    return _custom_error("invalid_custom_api_request")
                if headers is None:
                    headers = {}
                if not isinstance(headers, dict) or not all(
                    isinstance(name, str) and isinstance(value, str) for name, value in headers.items()
                ):
                    return _custom_error("invalid_custom_api_request")
                parsed_url = _custom_parse.urlsplit(_custom_gateway_url)
                if (
                    parsed_url.scheme != "https"
                    or not parsed_url.hostname
                    or parsed_url.username is not None
                    or parsed_url.password is not None
                    or parsed_url.path != "/v1"
                    or parsed_url.query
                    or parsed_url.fragment
                ):
                    return _custom_error("gateway_unavailable")
                payload = json.dumps(
                    {
                        "protocol_version": 1,
                        "connection_id": connection_id,
                        "credential_version": _custom_versions[connection_id],
                        "correlation_id": _custom_correlation_id,
                        "request": {"method": "GET", "path": path, "query": pairs, "headers": dict(headers)},
                    },
                    separators=(",", ":"),
                ).encode("utf-8")
                status, body = _custom_post(payload)
                if status != 200:
                    return _custom_refusal(body)
                if len(body) > _custom_read_cap:
                    return _custom_error("response_too_large")
                return _custom_answer(body, connection_id)
            except (_custom_http.HTTPException, TimeoutError, ValueError, OSError):
                return _custom_error("custom_api_unavailable")

        _inject_helper("call_minds_api", call_minds_api)
    except (KeyError, TypeError, ValueError) as exc:
        # The prompt still advertises the helper, so say on the controller's
        # stderr why the agent will meet a NameError instead of it.
        print(f"cloud custom API helper not injected: malformed connection references ({type(exc).__name__})",
              file=sys.stderr)

# Read-execute loop
_real_stdout = sys.stdout
# Cells arrive on a copy of the host's pipe that no child process inherits
# (`os.dup`), read as `sys.stdin` reads, and fd 0 reads nothing from here
# on. A program a cell starts inherits fd 0, so it can't read a later
# cell, with that cell's result token (`CELL_TOKEN_MARKER`), before the pad.
_real_stdin = open(os.dup(sys.stdin.fileno()), encoding=sys.stdin.encoding, errors=sys.stdin.errors,
                   newline=None if sys.platform == "win32" else "\n")
_devnull_fd = os.open(os.devnull, os.O_RDONLY)
os.dup2(_devnull_fd, sys.stdin.fileno())
os.close(_devnull_fd)

import threading

from anton.core.backends.wire import (
    HEARTBEAT_MARKER,
    LAST_OUTPUT_NAME,
    MAX_OUTPUT,
    TAIL_OUTPUT,
    WHOLE_OUTPUT_MAX,
    cut_output,
    PROGRESS_MARKER,
    STDOUT_CHUNK_MARKER,
    STDOUT_SCRUB_MARGIN,
    USER_TEXT_FORMATS,
    USER_TEXT_MARKER,
    USER_TEXT_MAX,
)


_saved_output: str | None = None


def _holds_saved_output() -> bool:
    """Whether `LAST_OUTPUT_NAME` is the output saved there, not a value the agent's code set."""
    return _saved_output is not None and namespace.get(LAST_OUTPUT_NAME) is _saved_output


def _save_last_output(text: str) -> bool:
    """Bind `text` to `LAST_OUTPUT_NAME` for later cells; False when the agent has its own value there."""
    global _saved_output
    if LAST_OUTPUT_NAME in namespace and not _holds_saved_output():
        return False
    _saved_output = namespace[LAST_OUTPUT_NAME] = text
    return True


# All _real_stdout writes go through this lock: the heartbeat thread writes
# concurrently with the main thread's progress()/result emission, and a torn
# line would corrupt the parent's line-oriented protocol.
_wire_lock = threading.Lock()

class _CellStream(io.StringIO):
    """A cell's stdout or stderr. Each write first takes in what programs have
    already printed, so the cell's own output and theirs keep their order."""

    take_in = None

    def write(self, text):
        if self.take_in is not None:
            self.take_in()
        return super().write(text)


def _capture_fd(fd: int, buf: _CellStream):
    """Point `fd` at a new pipe a thread reads into `buf`. Returns a function
    that ends the capture: what is written after it is read and dropped."""
    import codecs

    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)
    os.dup2(write_fd, fd)
    os.close(write_fd)
    target = [buf]
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    lock = threading.RLock()
    pad_pid = os.getpid()
    closed = [False]

    def read_waiting() -> bool:
        """Copy what is in the pipe now, up to one pipe's worth. False at its end."""
        taken = 0
        while taken < 65536:
            try:
                data = os.read(read_fd, 65536)
            except BlockingIOError:
                return True
            except OSError:
                data = b""
            if target[0] is not None:
                io.StringIO.write(target[0], decoder.decode(data, not data))
            if not data:
                return False
            taken += len(data)
        return True

    def take_in() -> None:
        # A forked child has a copy of this, and must not read the pad's pipe.
        if os.getpid() == pad_pid:
            with lock:
                if not closed[0]:
                    read_waiting()

    def pump() -> None:
        ready = select.poll()
        ready.register(read_fd, select.POLLIN)
        more = True
        while more:
            ready.poll()
            with lock:
                more = read_waiting()
                if not more:
                    closed[0] = True
                    os.close(read_fd)

    thread = threading.Thread(target=pump, daemon=True)
    thread.start()
    buf.take_in = take_in

    def end(deadline: float) -> None:
        # The pad's end of the pipe closes here. The thread then reads to the
        # end, unless a program the cell left running still holds the pipe.
        os.dup2(_null_out, fd)
        thread.join(max(0.0, deadline - time.monotonic()))
        buf.take_in = None
        target[0] = None

    return end


# A program a cell starts with no capture writes to the pad's fd 1 and fd 2.
# The host drops such lines from its pipe, so while a cell runs they go to
# its output, and the host's pipe moves to a descriptor no child inherits.
_capture_fds = sys.platform != "win32"
if _capture_fds:
    import select
    import time

    sys.stdout.flush()
    _real_stdout = open(os.dup(sys.stdout.fileno()), "w", buffering=1 if sys.stdout.line_buffering else -1,
                        encoding=sys.stdout.encoding, errors=sys.stdout.errors, newline="\n")
    sys.stdout = sys.__stdout__ = _real_stdout
    _null_out = os.open(os.devnull, os.O_WRONLY)

# Env override exists for tests only; <= 0 disables the heartbeat entirely
# (restoring pre-heartbeat watchdog behavior). Same guard as SESSION_MAX_BYTES:
# a malformed override must never stop the scratchpad from booting.
try:
    _HEARTBEAT_INTERVAL = float(
        os.environ.get("ANTON_SCRATCHPAD_HEARTBEAT_INTERVAL", "10")
    )
except ValueError:
    _HEARTBEAT_INTERVAL = 10.0

# Per-tick cap on salvage chunk size: bounds a single wire line even when a
# cell floods stdout between ticks; the remainder ships on later ticks.
_CHUNK_MAX = 8_192

# The heartbeat thread reads this; the main loop points "buf" at the current
# cell's out_buf (it is swapped on auto-install retry). "shipped" is used by
# the stdout-salvage chunking (see the main loop).
_cell_out: dict = {"buf": None, "shipped": 0}


def _heartbeat_loop(stop: threading.Event) -> None:
    # A tick with new cell output ships it as a salvage chunk instead of a
    # bare beat — any line is liveness, and the parent keeps the chunks so a
    # killed cell can still report what it printed before dying. json.dumps
    # gives one-line framing (newlines/unicode escaped); a torn trailing
    # line read off the StringIO mid-write is acceptable in a salvage path.
    while not stop.wait(_HEARTBEAT_INTERVAL):
        buf = _cell_out["buf"]
        text = buf.getvalue() if buf is not None else ""
        new = text[_cell_out["shipped"] :]
        with _wire_lock:
            if new:
                chunk = new[:_CHUNK_MAX]
                _cell_out["shipped"] += len(chunk)
                _real_stdout.write(
                    STDOUT_CHUNK_MARKER + " " + json.dumps(chunk) + "\n"
                )
            else:
                _real_stdout.write(HEARTBEAT_MARKER + "\n")
            _real_stdout.flush()


def progress(message=""):
    """Signal that long-running work is still active. Resets the inactivity timer."""
    with _wire_lock:
        _real_stdout.write(PROGRESS_MARKER + " " + str(message) + "\n")
        _real_stdout.flush()


_inject_helper("progress", progress)


# The last cell's print_to_user() allowance: its result token if its text reaches
# the user, else None, and the characters it can still send. print_to_user() reads
# it when called, so a thread left running by an earlier cell sends the current
# cell's token and its text shows under that cell, as print() does. Between cells
# it sends the last cell's token, and the host drops its text.
_cell_user_text = {"token": None, "left": 0}
_pad_pid = os.getpid()


def print_to_user(text, format="text"):
    """Show `text` to the user in the chat: as is (`format="text"`) or as markdown (`format="md"`)."""
    if format not in USER_TEXT_FORMATS:
        raise ValueError(f"format must be one of {', '.join(map(repr, USER_TEXT_FORMATS))}, not {format!r}")
    if os.getpid() != _pad_pid:
        # A forked child has copies of the cell's buffers and of the wire lock.
        message = "print_to_user() works only in the cell's own process: return the text and call it there"
        os.write(2, (message + "\n").encode())
        raise RuntimeError(message)
    text = str(text)
    if not text.strip():
        return
    with _wire_lock:
        token = _cell_user_text["token"]
        if token is not None:
            left = _cell_user_text["left"]
            _cell_user_text["left"] = left - min(len(text), left)
            # The margin lets the host scrub a secret that crosses the limit.
            sent = text[: left + STDOUT_SCRUB_MARGIN] if left else ""
            line = {"text": sent, "format": format, "total": len(text)}
            _real_stdout.write(f"{USER_TEXT_MARKER} {token} {json.dumps(line)}\n")
            _real_stdout.flush()
    if token is None:
        print(
            "[print_to_user] The user can't see this: text can't be shown directly here. "
            f"Put what they need in your reply.\n{text}"
        )


_inject_helper("print_to_user", print_to_user)


def _send_result(result: dict, token: str | None) -> None:
    """Write a cell's result block to the host, under the token the host
    sent with the cell (`wire.result_markers`)."""
    start, end = result_markers(token)
    with _wire_lock:
        _real_stdout.write(start + "\n")
        _real_stdout.write(json.dumps(result) + "\n")
        _real_stdout.write(end + "\n")
        _real_stdout.flush()


def sample(var, mode="preview", _name=None):
    """Inspect a variable with type-aware formatting.

    Args:
        var: The variable to inspect.
        mode: "preview" (default) — compact summary. "full" — complete dump.
        _name: Optional label printed as header (auto-detected when possible).

    Prints formatted output to stdout (captured by the cell).
    """
    _MAX_PREVIEW = 2000
    _MAX_FULL = 10000
    limit = _MAX_PREVIEW if mode == "preview" else _MAX_FULL

    header = f"[sample:{type(var).__name__}]"
    if _name:
        header = f"[sample:{_name} ({type(var).__name__})]"

    lines = [header]

    try:
        import pandas as _pd

        if isinstance(var, _pd.DataFrame):
            lines.append(f"Shape: {var.shape[0]} rows x {var.shape[1]} cols")
            lines.append(f"Columns: {list(var.columns)}")
            lines.append(f"Dtypes:\n{var.dtypes.to_string()}")
            if mode == "preview":
                lines.append(f"\nHead (5 rows):\n{var.head().to_string()}")
                if var.shape[0] > 5:
                    lines.append(f"\nTail (3 rows):\n{var.tail(3).to_string()}")
                nulls = var.isnull().sum()
                nulls = nulls[nulls > 0]
                if len(nulls) > 0:
                    lines.append(f"\nNull counts:\n{nulls.to_string()}")
            else:
                lines.append(f"\nDescribe:\n{var.describe(include='all').to_string()}")
                n = min(50, var.shape[0])
                lines.append(f"\nFirst {n} rows:\n{var.head(n).to_string()}")
                nulls = var.isnull().sum()
                nulls = nulls[nulls > 0]
                if len(nulls) > 0:
                    lines.append(f"\nNull counts:\n{nulls.to_string()}")
            print(_truncate_sample("\n".join(lines), limit))
            return

        if isinstance(var, _pd.Series):
            lines.append(f"Length: {len(var)}, Dtype: {var.dtype}, Name: {var.name}")
            if mode == "preview":
                lines.append(f"\nHead (10):\n{var.head(10).to_string()}")
            else:
                lines.append(f"\nDescribe:\n{var.describe().to_string()}")
                n = min(50, len(var))
                lines.append(f"\nFirst {n}:\n{var.head(n).to_string()}")
            print(_truncate_sample("\n".join(lines), limit))
            return
    except ImportError:
        pass

    try:
        import numpy as _np

        if isinstance(var, _np.ndarray):
            lines.append(f"Shape: {var.shape}, Dtype: {var.dtype}")
            if mode == "preview":
                flat = var.flatten()
                n = min(10, len(flat))
                lines.append(f"First {n} values: {flat[:n].tolist()}")
                if len(flat) > 10:
                    lines.append(f"Last 3 values: {flat[-3:].tolist()}")
                lines.append(
                    f"Min: {var.min()}, Max: {var.max()}, Mean: {var.mean():.4g}"
                )
            else:
                lines.append(
                    f"Min: {var.min()}, Max: {var.max()}, Mean: {var.mean():.4g}, Std: {var.std():.4g}"
                )
                lines.append(f"\n{repr(var)}")
            print(_truncate_sample("\n".join(lines), limit))
            return
    except ImportError:
        pass

    if isinstance(var, dict):
        lines.append(f"Keys ({len(var)}): {list(var.keys())[:20]}")
        if len(var) > 20:
            lines[-1] += f" ... (+{len(var) - 20} more)"
        if mode == "preview":
            for i, (k, v) in enumerate(var.items()):
                if i >= 10:
                    lines.append(f"  ... ({len(var) - 10} more entries)")
                    break
                val_repr = repr(v)
                if len(val_repr) > 120:
                    val_repr = val_repr[:120] + "..."
                lines.append(f"  {k!r}: {val_repr}")
        else:
            import json as _json

            try:
                lines.append(_json.dumps(var, indent=2, default=str))
            except (TypeError, ValueError):
                lines.append(repr(var))
        print(_truncate_sample("\n".join(lines), limit))
        return

    if isinstance(var, (list, tuple)):
        lines.append(f"Length: {len(var)}")
        if len(var) > 0:
            lines.append(
                f"Item types: {type(var[0]).__name__}"
                + (
                    f" (mixed)"
                    if len(var) > 1 and type(var[0]) != type(var[-1])
                    else ""
                )
            )
        if mode == "preview":
            n = min(5, len(var))
            for i in range(n):
                val_repr = repr(var[i])
                if len(val_repr) > 200:
                    val_repr = val_repr[:200] + "..."
                lines.append(f"  [{i}] {val_repr}")
            if len(var) > 5:
                lines.append(f"  ... ({len(var) - 5} more)")
                val_repr = repr(var[-1])
                if len(val_repr) > 200:
                    val_repr = val_repr[:200] + "..."
                lines.append(f"  [{len(var) - 1}] {val_repr}")
        else:
            for i, item in enumerate(var):
                val_repr = repr(item)
                if len(val_repr) > 500:
                    val_repr = val_repr[:500] + "..."
                lines.append(f"  [{i}] {val_repr}")
        print(_truncate_sample("\n".join(lines), limit))
        return

    if isinstance(var, (set, frozenset)):
        lines.append(f"Length: {len(var)}")
        items = sorted(var, key=repr)
        if mode == "preview":
            for item in items[:10]:
                lines.append(f"  {repr(item)}")
            if len(items) > 10:
                lines.append(f"  ... ({len(items) - 10} more)")
        else:
            for item in items:
                lines.append(f"  {repr(item)}")
        print(_truncate_sample("\n".join(lines), limit))
        return

    if isinstance(var, str):
        lines.append(f"Length: {len(var)}")
        if mode == "preview":
            preview = var[:500]
            if len(var) > 500:
                preview += f"\n... ({len(var) - 500} more chars)"
            lines.append(preview)
        else:
            lines.append(var)
        print(_truncate_sample("\n".join(lines), limit))
        return

    if isinstance(var, bytes):
        lines.append(f"Length: {len(var)} bytes")
        if mode == "preview":
            lines.append(repr(var[:200]))
            if len(var) > 200:
                lines.append(f"... ({len(var) - 200} more bytes)")
        else:
            lines.append(repr(var))
        print(_truncate_sample("\n".join(lines), limit))
        return

    lines.append(f"Type: {type(var).__module__}.{type(var).__qualname__}")
    # Show public attributes
    attrs = [a for a in dir(var) if not a.startswith("_")]
    if attrs:
        lines.append(f"Attributes ({len(attrs)}): {attrs[:20]}")
        if len(attrs) > 20:
            lines[-1] += f" ... (+{len(attrs) - 20} more)"
    r = repr(var)
    if mode == "preview" and len(r) > 500:
        r = r[:500] + "..."
    lines.append(f"Repr: {r}")
    print(_truncate_sample("\n".join(lines), limit))


def _truncate_sample(text, max_chars):
    """Truncate sample output to max_chars."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n... (truncated, {len(text)} chars total)"


_inject_helper("sample", sample)

_PDF_TEXT_CACHE = {}
_PDF_CACHE_ORDER = []
_PDF_CACHE_CHARS = 0
_PDF_CACHE_MAX_FILES = 32
_PDF_CACHE_MAX_CHARS = 32_000_000


def _pdf_cache_put(key, pages_data):
    global _PDF_CACHE_CHARS
    if key in _PDF_TEXT_CACHE:
        return
    entry_chars = sum(len(raw) + len(norm) for _, raw, norm in pages_data)
    if entry_chars > _PDF_CACHE_MAX_CHARS // 2:
        return
    while _PDF_CACHE_ORDER and (
        len(_PDF_CACHE_ORDER) >= _PDF_CACHE_MAX_FILES
        or _PDF_CACHE_CHARS + entry_chars > _PDF_CACHE_MAX_CHARS
    ):
        old_key = _PDF_CACHE_ORDER.pop(0)
        old_pages = _PDF_TEXT_CACHE.pop(old_key, None)
        if old_pages:
            _PDF_CACHE_CHARS = max(0, _PDF_CACHE_CHARS - sum(len(r) + len(n) for _, r, n in old_pages))
    _PDF_TEXT_CACHE[key] = pages_data
    _PDF_CACHE_ORDER.append(key)
    _PDF_CACHE_CHARS += entry_chars


def search_pdfs(query, root=".", max_hits=30, max_pages_per_file=None, max_seconds=20.0):
    """Fast cached, wall-clock-timed keyword/phrase search across workspace PDFs under ``root``.

    Intended for workspace PDF document questions only (do not use as a fallback
    for database/API queries or unsupported actions). Uses C++ ``pypdfium2`` when
    installed; otherwise combines C-level ``zlib`` stream prefiltering with
    selective ``pypdf`` extraction. Files whose names match the query and smaller
    PDFs are scanned first, and extracted page text is cached in-process.

    Args:
        query: Search string or list/tuple of phrases/terms.
        root: Directory or single PDF path to search (default ``"."``).
        max_hits: Maximum number of hit dicts to return (default 30).
        max_pages_per_file: Optional per-file page cap (default ``None``).
        max_seconds: Wall-clock time budget in seconds (default ``20.0``; ``None`` disables).

    Returns:
        List of dicts ``{"file", "page", "score", "snippet"}`` sorted by relevance.
    """
    import io as _io
    import re as _re
    import time as _time
    import zlib as _zlib
    from pathlib import Path as _Path

    deadline = (
        _time.monotonic() + float(max_seconds)
        if max_seconds is not None and float(max_seconds) > 0
        else None
    )

    def _expired():
        return deadline is not None and _time.monotonic() >= deadline

    _STOP = frozenset({
        "the", "of", "for", "in", "on", "to", "is", "are", "and", "or", "by",
        "at", "with", "from", "an", "be", "that", "this", "what", "how",
        "does", "do", "as", "it", "its", "their", "our", "your", "when",
    })
    _SKIP_DIRS = frozenset({".anton", ".git", "node_modules", "__pycache__", ".venv", "venv"})
    _NORM_RE = _re.compile(r"[^a-z0-9]+")
    _STREAM_RE = _re.compile(rb"stream\r?\n(.*?)\r?\n?endstream", _re.S)
    _TJ_TIGHT_RE = _re.compile(rb"\)\s*-?(?:[0-7]?\d(?:\.\d+)?)\s*\(")
    _TJ_WIDE_RE = _re.compile(rb"\)\s*-?\d+(?:\.\d+)?\s*\(")
    _NON_ALNUM_B = _re.compile(rb"[^a-z0-9]+")
    _COMPLEX_MARKERS = (b"/ToUnicode", b"/Identity-H", b"/Encrypt", b"/LZWDecode", b"/ASCII85Decode")

    def _norm(text):
        return _NORM_RE.sub(" ", text.lower()).strip()

    def _norm_stream_bytes(raw_bytes):
        s = _TJ_TIGHT_RE.sub(b"", raw_bytes)
        s = _TJ_WIDE_RE.sub(b" ", s)
        return _NON_ALNUM_B.sub(b" ", s.lower())

    is_multi = isinstance(query, (list, tuple, set))
    if is_multi:
        phrases = [_norm(str(q)) for q in query if _norm(str(q))]
        tokens = []
        for ph in phrases:
            for t in ph.split():
                if t not in _STOP and t not in tokens:
                    tokens.append(t)
    else:
        raw_q = _norm(str(query or ""))
        phrases = [raw_q] if raw_q else []
        raw_toks = raw_q.split()
        tokens = []
        for idx, t in enumerate(raw_toks):
            if t in _STOP:
                continue
            if t == "a" and idx == 0:
                continue
            if t not in tokens:
                tokens.append(t)
        if not tokens and raw_toks:
            tokens = raw_toks

    if not phrases and not tokens:
        return []

    def _compile_matcher(term):
        if len(term) <= 2:
            return _re.compile(rf"(?:^| ){_re.escape(term)}(?: |$)")
        return term

    phrase_matchers = [(ph, _compile_matcher(ph)) for ph in phrases]
    token_matchers = [(t, _compile_matcher(t)) for t in tokens]
    token_b_matchers = [
        (t, _re.compile(rb"(?:^| )" + _re.escape(t.encode("ascii", "ignore")) + rb"(?: |$)") if len(t) <= 2 else t.encode("ascii", "ignore"))
        for t in tokens
        if t.encode("ascii", "ignore")
    ]
    phrase_b_matchers = [
        (ph, _re.compile(rb"(?:^| )" + _re.escape(ph.encode("ascii", "ignore")) + rb"(?: |$)") if len(ph) <= 2 else ph.encode("ascii", "ignore"))
        for ph in phrases
        if ph.encode("ascii", "ignore")
    ]

    def _has(matcher, text):
        return bool(matcher.search(text)) if hasattr(matcher, "search") else (matcher in text)

    def _score_norm_text(norm_text):
        if is_multi:
            matched = [ph for ph, m in phrase_matchers if _has(m, norm_text)]
            if not matched:
                return False, 0, ""
            is_full = len(matched) == len(phrase_matchers)
            return is_full, len(matched) * 10 + (5 if is_full else 0), matched[0]
        if phrase_matchers and _has(phrase_matchers[0][1], norm_text):
            return True, 100 + len(tokens) * 10, phrase_matchers[0][0]
        matched_t = [t for t, m in token_matchers if _has(m, norm_text)]
        if not matched_t:
            return False, 0, ""
        if len(matched_t) == len(token_matchers):
            return True, 50 + len(matched_t) * 10, matched_t[0]
        min_partial = max(1, (len(token_matchers) + 1) // 2)
        if len(matched_t) >= min_partial:
            return False, len(matched_t) * 5, matched_t[0]
        return False, 0, ""

    def _make_snippet(raw_text, anchor, width=380):
        clean = " ".join(raw_text.split())
        if len(clean) <= width:
            return clean
        low = clean.lower()
        pos = -1
        for candidate in ([anchor] + list(phrases) + list(tokens)):
            if not candidate:
                continue
            p = low.find(candidate)
            if p >= 0:
                pos = p
                break
            pat = _re.compile(_re.escape(candidate).replace(r"\ ", r"[-_\s]+"), _re.I)
            m = pat.search(clean)
            if m:
                pos = m.start()
                break
        if pos < 0:
            return clean[:width] + "..."
        start = max(0, pos - width // 3)
        end = min(len(clean), start + width)
        prefix = "..." if start > 0 else ""
        suffix = "..." if end < len(clean) else ""
        return prefix + clean[start:end] + suffix

    root_path = _Path(root)
    if root_path.is_file():
        pdf_paths = [root_path] if root_path.suffix.lower() == ".pdf" else []
        base_dir = root_path.parent
    elif root_path.is_dir():
        base_dir = root_path
        pdf_paths = []
        for dirpath, dirnames, filenames in os.walk(root_path):
            dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS and not d.startswith(".")]
            for fn in filenames:
                if fn.lower().endswith(".pdf"):
                    pdf_paths.append(_Path(dirpath) / fn)
    else:
        return []

    if not pdf_paths:
        return []

    def _file_sort_key(p):
        fname = _norm(p.stem)
        fname_hits = sum(1 for t in tokens if len(t) >= 3 and t in fname)
        try:
            sz = p.stat().st_size
        except OSError:
            sz = 1 << 60
        return (-fname_hits, sz, str(p))

    pdf_paths.sort(key=_file_sort_key)

    def _rel(p):
        try:
            return str(p.relative_to(base_dir))
        except ValueError:
            return str(p)

    limit = max(1, int(max_hits)) if max_hits else 30

    try:
        import pypdfium2 as _pdfium
    except ImportError:
        _pdfium = None

    full_hits = []
    partial_hits = []

    def _score_cached_pages(rel_name, sz, pages_data):
        cap = int(max_pages_per_file) if max_pages_per_file else None
        for page_num, txt, norm_txt in pages_data:
            if cap is not None and page_num > cap:
                break
            if not norm_txt:
                continue
            is_full, sc, anchor = _score_norm_text(norm_txt)
            if sc <= 0:
                continue
            rec = {"file": rel_name, "page": page_num, "score": sc, "snippet": _make_snippet(txt, anchor), "_sz": sz}
            (full_hits if is_full else partial_hits).append(rec)

    if _pdfium is not None:
        for p in pdf_paths:
            if _expired() or (not is_multi and len(full_hits) >= limit):
                break
            rel_name = _rel(p)
            try:
                st = p.stat()
                sz = st.st_size
                cache_key = (str(p.resolve()), st.st_mtime_ns, sz)
            except OSError:
                continue
            cached = _PDF_TEXT_CACHE.get(cache_key)
            if cached is not None:
                _score_cached_pages(rel_name, sz, cached)
                continue
            try:
                doc = _pdfium.PdfDocument(str(p))
            except Exception:
                continue
            extracted = []
            timed_out = False
            try:
                total_pages = len(doc)
                n_pages = min(total_pages, int(max_pages_per_file)) if max_pages_per_file else total_pages
                for idx in range(n_pages):
                    if (idx & 7) == 0 and _expired():
                        timed_out = True
                        break
                    try:
                        page = doc[idx]
                        tp = page.get_textpage()
                        txt = tp.get_text_range() or ""
                        tp.close()
                        page.close()
                    except Exception:
                        continue
                    if not txt:
                        continue
                    norm_txt = _norm(txt)
                    extracted.append((idx + 1, txt, norm_txt))
                    is_full, sc, anchor = _score_norm_text(norm_txt)
                    if sc <= 0:
                        continue
                    rec = {"file": rel_name, "page": idx + 1, "score": sc, "snippet": _make_snippet(txt, anchor), "_sz": sz}
                    (full_hits if is_full else partial_hits).append(rec)
            finally:
                try:
                    doc.close()
                except Exception:
                    pass
            if not timed_out and max_pages_per_file is None:
                _pdf_cache_put(cache_key, extracted)
    else:
        from pypdf import PdfReader as _PdfReader

        def _stream_bytes_match_count(norm_b):
            if is_multi:
                return sum(1 for _, m in phrase_b_matchers if _has(m, norm_b))
            return sum(1 for _, m in token_b_matchers if _has(m, norm_b))

        deferred_partial_files = []
        full_target = len(phrase_b_matchers) if is_multi else len(token_b_matchers)
        min_partial_target = 1 if is_multi else max(1, (len(token_b_matchers) + 1) // 2)

        def _scan_with_pypdf(path_obj, data_bytes, use_page_prefilter, cache_key):
            rel_name = _rel(path_obj)
            sz = len(data_bytes)
            try:
                reader = _PdfReader(_io.BytesIO(data_bytes))
            except Exception:
                return
            pages = reader.pages
            total_pages = len(pages)
            n_pages = min(total_pages, int(max_pages_per_file)) if max_pages_per_file else total_pages
            extracted = []
            timed_out = False
            for idx in range(n_pages):
                if (idx & 7) == 0 and _expired():
                    timed_out = True
                    break
                page = pages[idx]
                if use_page_prefilter:
                    try:
                        contents = page.get_contents()
                        raw_c = contents.get_data() if contents is not None else b""
                    except Exception:
                        raw_c = None
                    if raw_c is not None and b" Do" not in raw_c:
                        norm_c = _norm_stream_bytes(raw_c)
                        if _stream_bytes_match_count(norm_c) < min_partial_target:
                            continue
                try:
                    txt = page.extract_text() or ""
                except Exception:
                    continue
                if not txt:
                    continue
                norm_txt = _norm(txt)
                if not use_page_prefilter:
                    extracted.append((idx + 1, txt, norm_txt))
                is_full, sc, anchor = _score_norm_text(norm_txt)
                if sc <= 0:
                    continue
                rec = {"file": rel_name, "page": idx + 1, "score": sc, "snippet": _make_snippet(txt, anchor), "_sz": sz}
                (full_hits if is_full else partial_hits).append(rec)
            if not use_page_prefilter and not timed_out and max_pages_per_file is None and cache_key is not None:
                _pdf_cache_put(cache_key, extracted)

        for p in pdf_paths:
            if _expired() or (not is_multi and len(full_hits) >= limit):
                break
            rel_name = _rel(p)
            try:
                st = p.stat()
                sz = st.st_size
                cache_key = (str(p.resolve()), st.st_mtime_ns, sz)
            except OSError:
                continue
            cached = _PDF_TEXT_CACHE.get(cache_key)
            if cached is not None:
                _score_cached_pages(rel_name, sz, cached)
                continue
            try:
                data = p.read_bytes()
            except Exception:
                continue
            can_prefilter = (
                bool(token_b_matchers or phrase_b_matchers)
                and not any(mk in data for mk in _COMPLEX_MARKERS)
            )
            if not can_prefilter:
                _scan_with_pypdf(p, data, use_page_prefilter=False, cache_key=cache_key)
                continue

            saw_text_op = False
            matched_keys = set()
            matchers_to_check = phrase_b_matchers if is_multi else token_b_matchers
            stream_timed_out = False
            for s_idx, sm in enumerate(_STREAM_RE.finditer(data)):
                if (s_idx & 31) == 0 and _expired():
                    stream_timed_out = True
                    break
                chunk = sm.group(1)
                try:
                    dec = _zlib.decompress(chunk)
                except Exception:
                    dec = chunk
                if not saw_text_op and (b"Tj" in dec or b"TJ" in dec or b"BT" in dec):
                    saw_text_op = True
                if len(matched_keys) < len(matchers_to_check):
                    norm_b = _norm_stream_bytes(dec)
                    for key, m in matchers_to_check:
                        if key not in matched_keys and _has(m, norm_b):
                            matched_keys.add(key)

            if stream_timed_out:
                break
            if not saw_text_op:
                _scan_with_pypdf(p, data, use_page_prefilter=False, cache_key=cache_key)
            elif len(matched_keys) >= full_target and full_target > 0:
                _scan_with_pypdf(p, data, use_page_prefilter=True, cache_key=cache_key)
            elif len(matched_keys) >= min_partial_target:
                deferred_partial_files.append((len(matched_keys), p, data, cache_key))

        if (not _expired()) and (not full_hits or (is_multi and len(full_hits) < limit)) and deferred_partial_files:
            deferred_partial_files.sort(key=lambda item: (-item[0], len(item[2])))
            for _, p, data, cache_key in deferred_partial_files:
                if _expired():
                    break
                _scan_with_pypdf(p, data, use_page_prefilter=True, cache_key=cache_key)

    chosen = (full_hits + partial_hits) if is_multi else (full_hits if full_hits else partial_hits)
    chosen.sort(key=lambda h: (-h["score"], h["_sz"], h["file"], h["page"]))
    out_limit = max(1, int(max_hits)) if max_hits else len(chosen)
    return [
        {"file": h["file"], "page": h["page"], "score": h["score"], "snippet": h["snippet"]}
        for h in chosen[:out_limit]
    ]


_inject_helper("search_pdfs", search_pdfs)

# --- Code Mode host-tool RPC bridge (`tools` namespace) ---
# Per-cell endpoint and bearer token set from CELL_TOOL_BRIDGE_MARKER right
# before exec() and cleared immediately afterwards so stale credentials never
# survive past the cell or enter namespace snapshots.
_cell_tool_bridge = {"url": None, "token": None}
_cell_tool_bridge_lock = threading.Lock()


class _HostToolsProxy:
    """Typed proxy to host-registered Anton tools over the loopback RPC bridge."""

    def _rpc(self, payload, *, timeout=180.0):
        with _cell_tool_bridge_lock:
            url = _cell_tool_bridge.get("url")
            token = _cell_tool_bridge.get("token")
        if not url or not token:
            raise RuntimeError("Host tool bridge is not active in this scratchpad cell.")
        import urllib.error as _urllib_error
        import urllib.request as _urllib_request

        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = _urllib_request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "Authorization": f"Bearer {token}",
            },
            method="POST",
        )
        # Bypass HTTP(S)_PROXY environment variables for loopback RPC.
        opener = _urllib_request.build_opener(_urllib_request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except _urllib_error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Host tool bridge HTTP {exc.code}: {body}") from None
        except Exception as exc:
            raise RuntimeError(f"Host tool bridge error: {exc}") from None
        return _json_loads(raw)

    def search(self, query=""):
        """List or search bridgeable host tools (`query=""` lists all)."""
        res = self._rpc({"op": "search", "query": str(query or "")})
        if not res.get("ok", True):
            raise RuntimeError(res.get("error") or "tools.search failed")
        return res.get("tools", [])

    def describe(self, name):
        """Return full description and input_schema for a host tool."""
        res = self._rpc({"op": "describe", "name": str(name)})
        if not res.get("ok", True):
            raise RuntimeError(res.get("error") or f"Unknown host tool: {name}")
        return res.get("tool", {})

    def call(self, _tool_name, /, **kwargs):
        """Call any bridgeable host tool by name and return its text result."""
        res = self._rpc({"op": "call", "name": str(_tool_name), "arguments": kwargs})
        if not res.get("ok", True) and "content" not in res:
            raise RuntimeError(res.get("error") or f"Host tool '{_tool_name}' failed")
        return res.get("content", "")

    def recall_skill(self, label, query=None, *, full=None, labels=None):
        """Load a skill into a Python string (keeps large skills in RAM)."""
        args = {"label": label}
        if labels:
            args["labels"] = list(labels)
        if query is not None:
            args["query"] = query
        if full is not None:
            args["full"] = bool(full)
        return self.call("recall_skill", **args)

    def recall_skills(self, *labels):
        """Load multiple skills in one Python expression as `{label: full_text}`."""
        return {str(lbl): self.recall_skill(str(lbl)) for lbl in labels}

    def read_file(self, path, start_line=1, end_line=-1, *, line_numbers=False):
        """Read a UTF-8 text file via host read_text_file."""
        return self.call(
            "read_text_file",
            path=path,
            start_line=start_line,
            end_line=end_line,
            line_numbers=line_numbers,
        )

    read_text_file = read_file

    def read_files(self, paths, max_chars_per_file=8000):
        """Batch-read multiple UTF-8 text files via host `read_text_file` -> `{path: text}`."""
        import glob as _glob
        if isinstance(paths, (str, os.PathLike)):
            s = str(paths)
            matched = sorted(_glob.glob(s, recursive=True)) if any(c in s for c in "*?[") else [s]
            path_list = matched
        else:
            path_list = []
            for p in (paths or ()):
                s = str(p)
                if any(c in s for c in "*?["):
                    path_list.extend(sorted(_glob.glob(s, recursive=True)))
                else:
                    path_list.append(s)
        limit = int(max_chars_per_file) if max_chars_per_file else 0
        out = {}
        for p in path_list:
            txt = self.read_file(p)
            if limit > 0 and len(txt) > limit:
                head_n = int(limit * 0.72)
                tail_n = max(120, limit - head_n - 110)
                omitted = max(0, len(txt) - head_n - tail_n)
                txt = (
                    f"{txt[:head_n]}\n... [{omitted:,} chars omitted; call "
                    f"`tools.read_file({p!r}, start_line=..., end_line=...)` for full lines] ...\n"
                    f"{txt[-tail_n:]}"
                )
            out[p] = txt
        return out

    def search_files(self, query, paths=None, max_hits=40, context_lines=0):
        """Fast case-insensitive text/regex search across workspace text files.

        Returns `[{"file", "line", "text"}]` up to `max_hits` (skipping dotfiles,
        `.anton`, `.git`, binaries, and files >2 MB).
        """
        import glob as _glob
        import re as _re
        from pathlib import Path as _Path

        _SKIP_DIRS = frozenset({".anton", ".git", "node_modules", "__pycache__", ".venv", "venv"})
        _BIN_EXTS = frozenset({
            ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".svg",
            ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".parquet", ".xlsx", ".xls",
            ".docx", ".pptx", ".pyc", ".so", ".dylib", ".dll", ".exe", ".bin", ".db", ".sqlite",
        })
        root = _Path(".").resolve()

        if isinstance(query, (list, tuple, set)):
            terms = [str(t).strip() for t in query if str(t).strip()]
            if not terms:
                return []
            pat = _re.compile("|".join(_re.escape(t) for t in terms), _re.IGNORECASE)
        else:
            q_str = str(query or "").strip()
            if not q_str:
                return []
            try:
                pat = _re.compile(q_str, _re.IGNORECASE)
            except _re.error:
                pat = _re.compile(_re.escape(q_str), _re.IGNORECASE)

        candidates = []
        if paths is None:
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
                for fn in sorted(filenames):
                    if fn.startswith("."):
                        continue
                    fp = _Path(dirpath) / fn
                    if fp.suffix.lower() in _BIN_EXTS:
                        continue
                    candidates.append(fp)
        else:
            raw_paths = [paths] if isinstance(paths, (str, os.PathLike)) else list(paths)
            seen = set()
            for item in raw_paths:
                s = str(item)
                expanded = sorted(_glob.glob(s, recursive=True)) if any(c in s for c in "*?[") else [s]
                for ep in expanded:
                    fp = _Path(ep).resolve()
                    if not (fp == root or root in fp.parents):
                        continue
                    if fp.is_dir():
                        for dirpath, dirnames, filenames in os.walk(fp):
                            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
                            for fn in sorted(filenames):
                                if fn.startswith("."):
                                    continue
                                cf = _Path(dirpath) / fn
                                if cf.suffix.lower() not in _BIN_EXTS and cf not in seen:
                                    seen.add(cf)
                                    candidates.append(cf)
                    elif fp.is_file() and not fp.name.startswith(".") and fp.suffix.lower() not in _BIN_EXTS:
                        if fp not in seen:
                            seen.add(fp)
                            candidates.append(fp)

        hits = []
        limit = max(1, int(max_hits)) if max_hits else 40
        ctx = max(0, min(3, int(context_lines or 0)))
        for fp in candidates:
            try:
                if fp.stat().st_size > 2 * 1024 * 1024:
                    continue
                raw = fp.read_bytes()
                if b"\x00" in raw[:4096]:
                    continue
                lines = raw.decode("utf-8", errors="replace").splitlines()
            except Exception:
                continue
            try:
                rel = str(fp.relative_to(root))
            except ValueError:
                rel = str(fp)
            for idx, ln in enumerate(lines):
                if pat.search(ln):
                    if ctx > 0:
                        lo = max(0, idx - ctx)
                        hi = min(len(lines), idx + ctx + 1)
                        snippet = " | ".join(l.strip() for l in lines[lo:hi] if l.strip())
                    else:
                        snippet = ln.strip()
                    if len(snippet) > 240:
                        m_hit = pat.search(snippet)
                        if m_hit:
                            st = max(0, m_hit.start() - 80)
                            en = min(len(snippet), st + 240)
                            snippet = ("..." if st > 0 else "") + snippet[st:en] + ("..." if en < len(snippet) else "")
                        else:
                            snippet = snippet[:237] + "..."
                    hits.append({"file": rel, "line": idx + 1, "text": snippet})
                    if len(hits) >= limit:
                        return hits
        return hits

    def memorize(self, entries=None, *, text=None, kind="lesson", scope=None, topic=""):
        """Save durable rules/facts/profile or user-requested memories; prints what was not saved."""
        if entries is None and text is not None:
            entry = {"text": text, "kind": kind}
            if scope is not None:
                entry["scope"] = scope
            if topic:
                entry["topic"] = topic
            entries = [entry]
        elif isinstance(entries, dict):
            entries = [entries]
        elif isinstance(entries, str):
            entry = {"text": entries, "kind": kind}
            if scope is not None:
                entry["scope"] = scope
            if topic:
                entry["topic"] = topic
            entries = [entry]
        reply = self.call("memorize", entries=entries or [])
        # A cell rarely prints this reply, and a refused memory must not pass for a saved one.
        if not reply.startswith("Memory updated: ") or "\nNot saved: " in reply:
            print(reply)
        return reply

    def list_artifacts(self, match=None, fields=None):
        """List workspace artifacts, newest first."""
        args = {}
        if match is not None:
            args["match"] = [match] if isinstance(match, str) else list(match)
        if fields is not None:
            args["fields"] = list(fields)
        return self.call("list_artifacts", **args)

    def create_artifact(self, name, description, type="html-app", primary=None, display=None):
        """Register a new artifact folder before writing non-generated files."""
        args = {"name": name, "description": description, "type": type}
        if primary is not None:
            args["primary"] = primary
        if display is not None:
            args["display"] = display
        return self.call("create_artifact", **args)

    def update_artifact(self, slug, *, primary=None, port=None, datasources=None, display=None):
        """Update mutable artifact metadata fields."""
        args = {"slug": slug}
        if primary is not None:
            args["primary"] = primary
        if port is not None:
            args["port"] = port
        if datasources is not None:
            args["datasources"] = datasources
        if display is not None:
            args["display"] = display
        return self.call("update_artifact", **args)

    def inspect_artifact(self, slug):
        """Read saved user state/controls of an inline/widget html-app."""
        return self.call("inspect_artifact", slug=slug)

    def create_skill_draft(self, name, description=None):
        """Claim a skill staging folder for an agent-authored skill draft."""
        args = {"name": name}
        if description is not None:
            args["description"] = description
        return self.call("create_skill_draft", **args)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)

        def _dynamic_call(**kwargs):
            return self.call(name, **kwargs)

        _dynamic_call.__name__ = name
        return _dynamic_call

    def __repr__(self):
        return (
            "<HostToolsProxy: search, describe, call, recall_skill, read_file, read_files, search_files, "
            "memorize, list_artifacts, create_artifact, update_artifact, "
            "inspect_artifact, create_skill_draft>"
        )


_host_tools_proxy = _HostToolsProxy()
_inject_helper("tools", _host_tools_proxy)

# --- Logging capture ---
# Libraries like httpx, urllib3, etc. use Python logging. By default these
# messages are silently dropped (no handler configured). We set up a handler
# that writes to a per-cell StringIO so the LLM can see connection info,
# warnings, and errors from libraries.
import logging as _logging


class _CellLogHandler(_logging.Handler):
    """Logging handler that writes to whichever StringIO is current."""

    def __init__(self):
        super().__init__(level=_logging.INFO)
        self.buf = None
        self.setFormatter(_logging.Formatter("%(name)s: %(message)s"))

    def emit(self, record):
        if self.buf is not None:
            try:
                self.buf.write(self.format(record) + "\n")
            except Exception:
                pass


_cell_log_handler = _CellLogHandler()
_logging.root.addHandler(_cell_log_handler)
_logging.root.setLevel(_logging.INFO)

# --- Cut results ---
# A source that caps a result says so in the body, and the agent summed capped
# rows as the whole even after printing the flag. httpx, requests (unless
# simplejson is installed) and json.load decode through json.loads.
_CUT_RESULT_KEYS = frozenset({
    "truncated", "hasmore", "incompleteresults", "nextpagetoken", "nextcursor",
    "nextlink", "odatanextlink", "nextrecordsurl", "nextpageurl",
})
_cut_result_keys = []
_json_loads = json.loads


def _cut_result_key(obj):
    for key, value in obj.items():
        if value and isinstance(key, str) and "".join(c for c in key.lower() if c.isalnum()) in _CUT_RESULT_KEYS:
            return key
    return None


def _loads_noting_cut_results(*args, **kwargs):
    obj = _json_loads(*args, **kwargs)
    try:
        if isinstance(obj, dict):
            # One level down too: paging often sits under "meta" or "pagination".
            for part in (obj, *(v for v in obj.values() if isinstance(v, dict))):
                key = _cut_result_key(part)
                if key:
                    _cut_result_keys.append(key)
                    break
    except Exception:
        pass
    return obj


json.loads = _loads_noting_cut_results


while True:
    lines = []
    eof = False
    try:
        # Use explicit readline() instead of iterating stdin.  On Windows,
        # Python's file iterator over a pipe uses internal block buffering
        # (~8 KB) and won't yield lines until the buffer fills or the pipe
        # closes — causing a deadlock.  readline() returns immediately on \n.
        while True:
            line = _real_stdin.readline()
            if not line:
                # EOF — parent closed stdin
                eof = True
                break
            stripped = line.rstrip("\r\n")
            if stripped == CELL_DELIM:
                break
            lines.append(line)
    except EOFError:
        eof = True
    if eof:
        break

    _cell_token = None
    if lines and lines[0].startswith(CELL_TOKEN_MARKER + " "):
        _token = lines[0][len(CELL_TOKEN_MARKER) + 1:].strip()
        # Hex, as the host makes it, so a cell line like `__ANTON_CELL_TOKEN__ = 1` stays code.
        if _token and all(c in "0123456789abcdef" for c in _token):
            _cell_token = _token
            lines.pop(0)

    _cell_shows_text = False
    if lines and lines[0].startswith(CELL_USER_TEXT_MARKER + " {"):
        lines.pop(0)
        _cell_shows_text = _cell_token is not None

    _cell_tool_bridge_cfg = None
    if lines and lines[0].startswith(CELL_TOOL_BRIDGE_MARKER + " {"):
        try:
            _tb_line = _json_loads(lines.pop(0)[len(CELL_TOOL_BRIDGE_MARKER):])
            _tb_url = _tb_line.get("url")
            _tb_tok = _tb_line.get("token")
            if isinstance(_tb_url, str) and _tb_url and isinstance(_tb_tok, str) and _tb_tok:
                _cell_tool_bridge_cfg = (_tb_url, _tb_tok)
        except (ValueError, AttributeError):
            _cell_tool_bridge_cfg = None

    _cell_audio_allowance = None
    if lines and lines[0].startswith(CELL_AUDIO_MARKER + " {"):
        try:
            _audio_line = _json_loads(lines.pop(0)[len(CELL_AUDIO_MARKER):])
            _a_calls, _a_cell = _audio_line.get("calls"), _audio_line.get("cell_seconds")
            if isinstance(_a_calls, int) and not isinstance(_a_calls, bool):
                _cell_audio_allowance = (max(0, _a_calls), _audio_line.get("spend_limit") is True,
                                         _a_cell if isinstance(_a_cell, int) and _a_cell > 0 else None)
        except (ValueError, AttributeError):
            _cell_audio_allowance = None

    _cell_video_allowance = None
    if lines and lines[0].startswith(CELL_VIDEOS_MARKER + " {"):
        try:
            _videos_line = _json_loads(lines.pop(0)[len(CELL_VIDEOS_MARKER):])
            _v_clips, _v_seconds = _videos_line.get("clips"), _videos_line.get("seconds")
            if all(isinstance(v, int) and not isinstance(v, bool) for v in (_v_clips, _v_seconds)):
                _v_cell = _videos_line.get("cell_seconds")
                _cell_video_allowance = (max(0, _v_clips), max(0, _v_seconds), _videos_line.get("spend_limit") is True,
                                         _v_cell if isinstance(_v_cell, int) and _v_cell > 0 else None)
        except (ValueError, AttributeError):
            _cell_video_allowance = None

    _cell_image_allowance = None
    _cell_spend_limit = False
    if lines and lines[0].startswith(CELL_IMAGES_MARKER + " {"):
        try:
            _images_line = _json_loads(lines.pop(0)[len(CELL_IMAGES_MARKER):])
            _allowed = _images_line.get("allowed")
            _cell_spend_limit = _images_line.get("spend_limit") is True
        except (ValueError, AttributeError):
            _allowed = None
        if isinstance(_allowed, int) and not isinstance(_allowed, bool):
            _cell_image_allowance = max(0, _allowed)

    _cell_trace = None
    # The JSON object's "{" keeps a cell line like `__ANTON_CELL_TRACE__ = 1` code.
    if lines and lines[0].startswith(CELL_TRACE_MARKER + " {"):
        from anton.core.llm.tracing import trace_context_from_json

        _cell_trace = trace_context_from_json(lines.pop(0)[len(CELL_TRACE_MARKER):])

    code = "".join(lines)
    # Heal lone surrogates before compile() — a non-ASCII Windows path byte can
    # arrive surrogate-escaped over stdin and would crash compile() with
    # "surrogates not allowed" (ENG-981).
    code = heal_surrogate_source(code)
    if not code.strip():
        _send_result({"stdout": "", "stderr": "", "logs": "", "error": None}, _cell_token)
        continue

    # Liveness heartbeat: a daemon thread pings the real pipe while this cell
    # runs, so the parent's inactivity watchdog sees activity through a
    # deliberate sleep or a blocking call, not just through stdout/progress().
    _hb_stop = threading.Event()
    _hb_thread = None
    if _HEARTBEAT_INTERVAL > 0:
        _hb_thread = threading.Thread(
            target=_heartbeat_loop, args=(_hb_stop,), daemon=True
        )
        _hb_thread.start()
    try:
        _cwd_before = os.getcwd()
        out_buf = _CellStream()
        err_buf = _CellStream()
        log_buf = io.StringIO()
        # Reset "shipped" BEFORE re-pointing "buf": the heartbeat thread may
        # read between the two assignments, and the worst case must be a
        # re-shipped duplicate chunk, never a skipped one.
        _cell_out["shipped"] = 0
        _cell_out["buf"] = out_buf
        with _cell_images_lock:
            _cell_images["made"] = 0
            _cell_images["allowed"] = _cell_image_allowance
            _cell_images["spend_limit"] = _cell_spend_limit
        with _wire_lock:
            _cell_user_text["token"] = _cell_token if _cell_shows_text else None
            _cell_user_text["left"] = USER_TEXT_MAX
        with _cell_videos_lock:
            if _cell_video_allowance is None:
                _cell_videos.update(clips=None, seconds=0, spend_limit=False, cell_seconds=None)
            else:
                _cell_videos.update(clips=_cell_video_allowance[0], seconds=_cell_video_allowance[1],
                                    spend_limit=_cell_video_allowance[2], cell_seconds=_cell_video_allowance[3])
        _video_helper = _INJECTED_HELPERS.get("generate_video")
        if _video_helper is not None:
            if _cell_video_allowance is None:
                if namespace.get("generate_video") is _video_helper:
                    del namespace["generate_video"]
            else:
                namespace.setdefault("generate_video", _video_helper)
        with _cell_audio_lock:
            _a = _cell_audio_allowance or (None, False, None)
            _cell_audio.update(calls=_a[0], spend_limit=_a[1], cell_seconds=_a[2])
        # Each audio helper is bound only while the host offers audio and its own model is set.
        from anton.core.llm.audio import profile_from_env as _audio_profile_from_env

        _audio_models = _audio_profile_from_env(os.environ) if _cell_audio_allowance is not None else {}
        for _name, _key in (("generate_music", "audio_music_model"), ("generate_sfx", "audio_sfx_model"),
                            ("speak", "audio_voiceover_model"), ("list_voices", "audio_voiceover_model")):
            _helper = _INJECTED_HELPERS.get(_name)
            if _helper is None:
                continue
            if _audio_models.get(_key):
                namespace.setdefault(_name, _helper)
            elif namespace.get(_name) is _helper:
                del namespace[_name]
        # Bound only while the host offers it this turn; an agent's own binding of the name stays.
        _image_helper = _INJECTED_HELPERS.get("generate_image")
        if _image_helper is not None:
            if _cell_image_allowance is None:
                if namespace.get("generate_image") is _image_helper:
                    del namespace["generate_image"]
            else:
                namespace.setdefault("generate_image", _image_helper)
        with _cell_tool_bridge_lock:
            if _cell_tool_bridge_cfg is not None:
                _cell_tool_bridge["url"], _cell_tool_bridge["token"] = _cell_tool_bridge_cfg
            else:
                _cell_tool_bridge["url"] = None
                _cell_tool_bridge["token"] = None
        _tools_helper = _INJECTED_HELPERS.get("tools")
        if _tools_helper is not None:
            if _cell_tool_bridge_cfg is None:
                if namespace.get("tools") is _tools_helper:
                    del namespace["tools"]
            else:
                namespace.setdefault("tools", _tools_helper)
        error = None
        # The line of its own code the cell stopped at, read from the
        # traceback rather than from the error's text, which the cell shapes.
        stopped_at = None
        compiled = None
        namespace[EXPLAINABILITY_QUERIES_NAME] = []
        _cut_result_keys.clear()
        _cell_log_handler.buf = log_buf

        sys.stdout = out_buf
        sys.stderr = err_buf
        _fd_ends = []
        if _capture_fds:
            try:
                _fd_ends = [_capture_fd(1, out_buf), _capture_fd(2, err_buf)]
            except OSError:
                pass
        try:
            compiled = compile(code, CELL_FILENAME, "exec")
            exec(compiled, namespace)
        except ModuleNotFoundError as _mnf:
            # Don't pip-install a name pulled from an exception — it may be a
            # hallucinated import, and the string is attacker-controllable.
            # Hint goes before the traceback: callers key off its last line.
            hint = ""
            if _mnf.name:
                hint = MISSING_MODULE_HINT.format(name=_mnf.name)
            error = hint + traceback.format_exc()
            stopped_at = cell_stopped_at(_mnf.__traceback__, compiled)
        except Exception as _exc:
            error = traceback.format_exc()
            stopped_at = cell_stopped_at(_exc.__traceback__, compiled)
        finally:
            with _cell_tool_bridge_lock:
                _cell_tool_bridge["url"] = None
                _cell_tool_bridge["token"] = None
            _fd_deadline = time.monotonic() + 0.5 if _fd_ends else 0.0
            for _end in _fd_ends:
                _end(_fd_deadline)
            sys.stdout = _real_stdout
            sys.stderr = sys.__stderr__
            _cell_log_handler.buf = None

        stdout_full = out_buf.getvalue()
        if _cut_result_keys:
            # Ahead of the output, so clipping a long output cannot drop it.
            stdout_full = (
                f"Note: {len(_cut_result_keys)} JSON result(s) read in this cell said they "
                f"hold only part of the data ({', '.join(sorted(set(_cut_result_keys)))}). "
                "Rows from a cut result are not all the rows: page or split the query until "
                "no result is cut, or say the figure is partial, before counting, totalling "
                "or ranking them.\n" + stdout_full
            )
        stdout_val = stdout_full
        last_output_saved = False
        if len(stdout_full) > WHOLE_OUTPUT_MAX:
            last_output_saved = _save_last_output(stdout_full)
            # For readers other than LocalScratchpadRuntime. They scrub after
            # this cut, so only the start is kept: a cut start of the end could
            # open with the rest of a secret.
            stdout_val = cut_output(
                stdout_full[:MAX_OUTPUT],
                "",
                omitted=len(stdout_full) - MAX_OUTPUT,
                rest=(MAX_OUTPUT, min(2 * MAX_OUTPUT, len(stdout_full))) if last_output_saved else None,
                partial=len(stdout_full) > 2 * MAX_OUTPUT,
            )

        # Warn-only chdir visibility (ENG-578 fix #5): a cell's os.chdir
        # silently persists into every later cell of this pad — tell the
        # model instead of resetting, so deliberate chdir workflows keep
        # working. Appended AFTER the truncation clamp so the note can never
        # be truncated away, and regardless of `error` so a cell that raised
        # after the chdir still reports it.
        cwd_note = ""
        _cwd_after = os.getcwd()
        if _cwd_after != _cwd_before:
            cwd_note = (
                f"Note: this cell changed the working directory from {_cwd_before} "
                f"to {_cwd_after}; it persists for subsequent cells in this scratchpad.\n"
            )
            stdout_val = (
                stdout_val
                + ("\n" if stdout_val and not stdout_val.endswith("\n") else "")
                + cwd_note
            )

        # Persist session after each cell. Keep the return value: a swallowed failure here
        # is exactly how ENG-1124 stayed invisible for two months.
        # Out of the namespace meanwhile: dill stores a function with all its globals.
        _kept_output = namespace.pop(LAST_OUTPUT_NAME) if _holds_saved_output() else None
        try:
            _session_dump_note = _dump_namespace(namespace)
        finally:
            if _kept_output is not None:
                namespace[LAST_OUTPUT_NAME] = _kept_output
        if _session_dump_note:
            _session_notes.append(_session_dump_note)

        # Surface persistence problems on `logs`, never on `error` — see `_session_notes`.
        logs_val = log_buf.getvalue()
        if _session_notes:
            logs_val = (logs_val.rstrip("\n") + "\n\n" if logs_val.strip() else "") + "\n".join(
                _session_notes
            )
            _session_notes.clear()
    finally:
        # Always stop the heartbeat, even if result assembly above raised —
        # otherwise the thread leaks and keeps ticking into the next cell's
        # read loop (see test_no_stray_beats_corrupt_next_cell).
        _hb_stop.set()
        if _hb_thread is not None:
            _hb_thread.join(timeout=2)
        _cell_out["buf"] = None

    stderr_full = err_buf.getvalue()
    result = {
        "stdout": stdout_val,
        # One result line has to fit the host's read, so only the end of a long stderr goes.
        "stderr": stderr_full[-MAX_OUTPUT:],
        "logs": logs_val,
        "error": error,
        "stopped_at": stopped_at,
        "explainability_queries": list(namespace.get(EXPLAINABILITY_QUERIES_NAME, [])),
    }
    if len(stderr_full) > MAX_OUTPUT:
        result["stderr_total"] = len(stderr_full)
    if len(stdout_full) > WHOLE_OUTPUT_MAX:
        # For LocalScratchpadRuntime, which scrubs before it cuts. Only for cut
        # output: every reader of this result gets it, and "stdout" is unchanged.
        result["last_output_saved"] = last_output_saved
        result["stdout_head"] = stdout_full[: MAX_OUTPUT + STDOUT_SCRUB_MARGIN]
        result["stdout_tail"] = stdout_full[-(TAIL_OUTPUT + STDOUT_SCRUB_MARGIN) :]
        result["stdout_total"] = len(stdout_full)
        result["cwd_note"] = cwd_note
    _send_result(result, _cell_token)
