"""`python -m anton.cloud_turn` - the sandbox-pod turn entrypoint.

Contract (matches scratchpad-controller + cowork-server):
  stdin : the TurnRequestV1 JSON line; then, for an interactive turn, one
          answer line per user answer, and for any turn one line per message
          the user adds or takes back (see contract.py). The live-pod exec
          never closes stdin.
  stdout: JSONL events (see contract.py) - deltas, steps, ask_user questions,
          then exactly one terminal
  stderr: diagnostic logs; logged tracebacks omit provider error bodies
  exit  : 0 (the controller detects the terminal from the event, not the code)

stdout is isolated at the OS file-descriptor level: the real FD 1 is duplicated
to a private, non-inheritable descriptor used only for protocol events, and
process FD 1 is redirected to stderr. So `print()`, `os.write(1, ...)`,
native-library writes, and child-process stdout can never corrupt the stream.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import json
import logging
from anton.diagnostics import configure_logging, make_formatter
from structlog.contextvars import bind_contextvars, bound_contextvars
import os
import sys
import time
from collections.abc import Callable, Iterator
from typing import BinaryIO, TextIO

from anton.cloud_turn.addons import CloudAddons
from anton.cloud_turn.contract import ARTIFACTS_TOUCHED_KEY, MAX_ARTIFACTS_TOUCHED, TurnRequestV1
from anton.cloud_turn.elicitor import (
    CloudElicitor,
    ask_user_answered_event,
    ask_user_event,
)
from anton.cloud_turn.history_rows import split_turn_into_rows
from anton.cloud_turn.launcher import forbid_same_user_access, refuse_turn
from anton.cloud_turn.session import (
    build_cloud_chat_session,
    build_turn_content,
    drain_pending_connectors,
    drain_pending_forget,
    drain_pending_memory,
    resolve_trusted_workspace_path,
    drain_pending_skills,
    remove_staged_skills,
)
from anton.cloud_turn.host_tools import CloudHostTools
from anton.cloud_turn.preview_check import CloudPreviewChecks
from anton.cloud_turn.stdin import start_answer_reader
from anton.core.browser.tool import tidy_after_turn
from anton.core.llm.liveness import MODEL_WAIT_PHASE, MODEL_WAIT_TICK_S
from anton.core.llm.provider import ProviderErrorFilter

logger = logging.getLogger(__name__)

# Trace-block keys the pod applies to the session config rather than forwarding
# as per-turn Langfuse metadata (see `stream_turn`).
_SESSION_CONFIG_TRACE_KEYS = frozenset({"surface", "user_id", "organization_id"})

#: Bound step-event payloads (tool args / results) on the wire. Cowork's SSE
#: formatter caps results and other tools' args at the same length but keeps a
#: scratchpad call's args whole; a remote turn's are cut here, and remote turns
#: run no write check.
MAX_STEP_CHARS = 65536
MAX_PROGRESS_CHARS = 2000
#: Per-string-field cap when shrinking a cell-result JSON to fit the wire.
RESULT_FIELD_CAP = 16384
#: Rate limit for repeat progress events on the wire — agent code can call
#: progress() in a tight loop; step-creating/closing phases are never dropped.
#: Matches cowork's SSE-side PROGRESS_THROTTLE.
PROGRESS_WIRE_INTERVAL = 0.25

#: cowork-server's figure sources split a cut cell result at this marker
#: (cowork/harnesses/anton_harness/figure_sources.py).
_TRUNCATION_MARKER = "\n[… truncated …]\n"


def _clip_result_content(content: str, cap: int = MAX_STEP_CHARS) -> str:
    """Bound a tool result without losing its verdict.

    Exec results are cell JSON whose `error` field decides ok/timeout/error
    downstream (cowork's classify_cell_status parses it structurally), so
    shrink the bulky fields and keep the JSON — and `error` — intact. A blind
    prefix cut made long failed cells render as successful. Non-JSON content
    falls back to a middle clip so trailing error text still survives."""
    if len(content) <= cap:
        return content
    try:
        cell = json.loads(content)
    except (ValueError, TypeError):
        cell = None
    if isinstance(cell, dict):
        for key, val in cell.items():
            if key != "error" and isinstance(val, str) and len(val) > RESULT_FIELD_CAP:
                keep = RESULT_FIELD_CAP // 2
                cell[key] = val[:keep] + _TRUNCATION_MARKER + val[-keep:]
        clipped = json.dumps(cell)
        if len(clipped) <= cap:
            return clipped
        content = clipped
    head = cap * 3 // 4
    tail = cap - head - len(_TRUNCATION_MARKER)
    return content[:head] + _TRUNCATION_MARKER + content[-tail:]

#: Bound the single request line so a malformed/huge stdin can't exhaust memory.
MAX_REQUEST_BYTES = 10 * 1024 * 1024
#: Keep wire error strings short and log-safe.
MAX_ERROR_MESSAGE_CHARS = 300


def _scrub(exc: Exception) -> str:
    """Short, credential-scrubbed error string for the wire. ProviderErrorFilter
    separately removes provider bodies from logged diagnostics."""
    from anton.utils.datasources import scrub_credentials

    text = scrub_credentials(f"{type(exc).__name__}: {exc}")
    if len(text) > MAX_ERROR_MESSAGE_CHARS:
        text = text[: MAX_ERROR_MESSAGE_CHARS - 1] + "…"
    return text


def _stderr_log_handler(*, stream: TextIO) -> logging.Handler:
    """The pod's root stderr handler. Its filter sees every record any logger
    sends to it, so no logged traceback prints a provider error body."""
    handler = logging.StreamHandler(stream)
    handler.addFilter(ProviderErrorFilter())
    handler.setFormatter(make_formatter())
    return handler


def _protocol_line(event: dict) -> bytes:
    return (json.dumps(event) + "\n").encode("utf-8")


def _forget_events(entries: list[dict]) -> Iterator[dict]:
    """Keep JSONL below the local relay's 64 KiB line limit where possible.

    Never split or truncate a single entry. The receiver handles that case.
    Account for JSON escapes, separators, the envelope and the newline.
    """
    event = {"kind": "memory_forget", "entries": []}
    overhead = len(_protocol_line(event))
    size = overhead
    batch = []
    for entry in entries:
        length = len(json.dumps(entry).encode("utf-8"))
        if batch and size + len(b", ") + length >= 64 * 1024:
            yield {**event, "entries": batch}
            batch = []
            size = overhead
        size += length + (len(b", ") if batch else 0)
        batch.append(entry)
    if batch:
        yield {**event, "entries": batch}


@contextlib.contextmanager
def _isolated_protocol_stdout():
    """OS-level stdout isolation. Yields ``emit(event: dict)`` writing JSONL to
    the saved protocol descriptor; everything else (FD 1) goes to stderr."""
    sys.stdout.flush()
    sys.stderr.flush()
    stderr_fd = sys.stderr.fileno()

    protocol_fd = os.dup(1)
    os.set_inheritable(protocol_fd, False)  # children never inherit the protocol channel
    os.dup2(stderr_fd, 1)                   # any write to fd 1 now lands on stderr
    saved_sys_stdout = sys.stdout
    sys.stdout = sys.stderr
    # The entrypoint owns the pod's logging. `force` replaces any root handler
    # configured before main(), so the filtered handler is the only one on stderr.
    configure_logging(stream=sys.stderr)
    logging.getLogger().handlers[0].addFilter(ProviderErrorFilter())

    def emit(event: dict) -> None:
        data = _protocol_line(event)
        view = memoryview(data)
        while view:  # os.write may partial-write; loop until fully flushed
            n = os.write(protocol_fd, view)
            view = view[n:]

    try:
        yield emit
    finally:
        with contextlib.suppress(Exception):
            sys.stderr.flush()
        sys.stdout = saved_sys_stdout
        os.close(protocol_fd)


class _WireClock:
    """``emit`` plus the time the last protocol line went out.

    Every line the turn writes goes through it except the heartbeat. A
    heartbeat only resets the controller's stall timer and never reaches
    cowork-server, so it is not activity on the wire a user's idle bound sees.
    """

    def __init__(self, *, emit: Callable[[dict], None]) -> None:
        self._emit = emit
        self.last_line_at = time.monotonic()

    def __call__(self, event: dict) -> None:
        self._emit(event)
        self.last_line_at = time.monotonic()


def _model_wait_line(*, session, wire: _WireClock) -> dict | None:
    """The still-working progress line to write now, or None.

    Written only when the session reports a model call waiting on the provider
    and nothing else has gone out for ``MODEL_WAIT_TICK_S``. A hung tool, cell
    or question reports no wait, so it still goes quiet on the wire. Catches
    its own errors: it runs in the heartbeat task, and a dead heartbeat trips
    the controller's stall window.
    """
    try:
        calls = getattr(session, "model_calls", None)
        if calls is None:
            return None
        if time.monotonic() - wire.last_line_at < MODEL_WAIT_TICK_S:
            return None
        snapshot = calls.snapshot()
        if snapshot is None:
            return None
        return {"kind": "progress", "phase": MODEL_WAIT_PHASE,
                "message": snapshot.message[:MAX_PROGRESS_CHARS],
                "eta_seconds": snapshot.open_for_s,
                "id": None, "ok": None}
    except Exception:
        logger.warning("model-wait check failed (non-fatal)", exc_info=True)
        return None


async def _close(session) -> None:
    close = getattr(session, "close", None)
    if close is None:
        return
    try:
        result = close()
        if inspect.isawaitable(result):
            await result
    except Exception:
        logger.warning("cloud session close failed (non-fatal)", exc_info=True)


async def _settle_memory(session) -> None:
    """Await memory encoding the session registered. Optional like ``close``, and
    best-effort: a lost memory must never cost the turn its reply."""
    settle = getattr(session, "settle_memory_writes", None)
    if settle is None:
        return
    try:
        await settle()
    except Exception:
        logger.warning("memory settle failed (non-fatal)", exc_info=True)


def _accepts(builder, name: str) -> bool:
    """Whether the session builder takes keyword NAME (a test double or an older builder may not)."""
    import inspect

    try:
        params = inspect.signature(builder).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _run_all(callbacks: list[Callable[[], None]]) -> None:
    """Run each callback in order (stdin EOF closes every bridge that waits on it)."""
    for callback in callbacks:
        callback()


async def stream_turn(
    raw_line: str, emit, session_builder=None, stdin: BinaryIO | None = None
) -> None:
    with bound_contextvars(conversation_id=None):
        await _stream_turn(raw_line, emit, session_builder, stdin)


async def _stream_turn(
    raw_line: str, emit, session_builder=None, stdin: BinaryIO | None = None
) -> None:
    """Parse the request, run one turn, and emit exactly one terminal event.

    Streaming: assistant text is emitted as ``delta`` events as it arrives, then
    a ``turn_completed`` naming the artifacts the turn touched. Any failure
    (parse or turn) -> one ``turn_failed`` with a scrubbed error string, plus
    ``reset_at`` when the failure is a MindsHub billing stop that knows when
    its limit lifts, ``budget_scope`` / ``budget_period`` / ``budget_model`` when it is a spent
    budget whose scope or period the gateway named, ``window`` when it is a spent plan
    window the gateway named, and ``required_tier`` when it is a model outside the plan's
    tier and the gateway named the tier that covers it.

    A background ticker emits a bare ``heartbeat`` event every
    ``ANTON_CLOUD_TURN_HEARTBEAT_SECONDS`` (default 5) so long-but-alive turns
    keep the controller's stall timer reset. On the same tick it writes a
    ``model_wait`` progress line when the session reports a model call waiting
    on the provider and the wire has been quiet for ``MODEL_WAIT_TICK_S``, so
    cowork-server's and the UI's idle bounds see a silent model call as alive.
    It is cancelled once the turn ends. ``emit`` is a synchronous ``os.write``
    with no ``await`` inside, so the ticker and the delta loop cannot
    interleave mid-line - no lock needed.
    """
    from anton.core.llm.provider import (
        BudgetExceededError,
        MindsHubBillingStop,
        ModelNotInTierError,
        StreamAskUser,
        StreamAskUserAnswered,
        StreamBrowserSession,
        StreamComplete,
        StreamContextCompacted,
        StreamTaskProgress,
        StreamTextDelta,
        StreamToolResult,
        StreamToolUseDelta,
        StreamToolUseEnd,
        StreamToolUseStart,
        StreamServedModels,
        StreamTurnEnded,
        StreamWebSources,
        WindowAllowanceExhaustedError,
    )
    from anton.core.llm.web_sources import web_sources_wire

    builder = session_builder or build_cloud_chat_session
    session = None
    interval = float(os.environ.get("ANTON_CLOUD_TURN_HEARTBEAT_SECONDS", "5"))
    wire = _WireClock(emit=emit)

    async def _heartbeat() -> None:
        try:
            while True:
                await asyncio.sleep(interval)
                emit({"kind": "heartbeat"})
                line = _model_wait_line(session=session, wire=wire)
                if line is not None:
                    wire(line)
        except asyncio.CancelledError:
            return

    hb = asyncio.create_task(_heartbeat())
    # A teardown crash / CancelledError escapes `except Exception`, so guarantee
    # a terminal event in `finally` — else the turn dies with no terminal and
    # the controller reports a silent "unexpected error".
    terminal_emitted = False
    elicitor = None
    preview_checks = None
    host_tools = None
    addons = CloudAddons(wire)
    try:
        req = TurnRequestV1.from_json(raw_line)
        bind_contextvars(conversation_id=req.conversation_id)
        build = functools.partial(builder, req)
        if req.interactive and stdin is not None:
            # Before the build: the build is what registers `ask_user`, and a
            # question must never be asked with nothing reading its answer.
            elicitor = CloudElicitor(wire, defer_already_answered=True)
            build = functools.partial(builder, req, elicitor=elicitor)
        if req.preview_checks and stdin is not None and _accepts(builder, "preview_checker"):
            # The user's open preview checks an edited artifact; the host
            # answers on stdin (cloud_turn/preview_check.py).
            preview_checks = CloudPreviewChecks(wire)
            build = functools.partial(build, preview_checker=preview_checks)
        if req.host_tools and stdin is not None and _accepts(builder, "host_tools"):
            # Tools the host runs; their progress and results come back on
            # stdin (cloud_turn/host_tools.py), so there are none without it.
            host_tools = CloudHostTools(wire)
            build = functools.partial(build, host_tools=host_tools)
        if stdin is not None:
            # For every turn, not only interactive ones: a message the user
            # adds mid-task (ENG-4194) arrives here too. Lines that land before
            # `addons.attach` below are refused (see cloud_turn/addons.py).
            # Only the hooks this turn has go in as keywords, so a turn
            # without them calls the reader with positional args as before.
            hooks: dict = {}
            closers: list[Callable[[], None]] = []
            if elicitor is not None:
                closers.append(elicitor.close)
            if preview_checks is not None:
                hooks["deliver_check"] = preview_checks.deliver
                closers.append(preview_checks.close)
            if host_tools is not None:
                hooks["deliver_host_tool"] = host_tools.deliver
                closers.append(host_tools.close)
            on_close = functools.partial(_run_all, closers) if closers else None
            if hooks:
                if on_close is not None:
                    hooks["on_close"] = on_close
                start_answer_reader(stdin, asyncio.get_running_loop(),
                                    elicitor.deliver if elicitor else None, addons.deliver, **hooks)
            elif on_close is not None:
                start_answer_reader(stdin, asyncio.get_running_loop(),
                                    elicitor.deliver if elicitor else None, addons.deliver, None, on_close)
            else:
                start_answer_reader(stdin, asyncio.get_running_loop(),
                                    elicitor.deliver if elicitor else None, addons.deliver)
        # build_cloud_chat_session() can block synchronously for several
        # seconds (a turn-key OAuth token fetch per connector) — run it off
        # the event loop thread so the heartbeat ticker above keeps firing
        # instead of the controller seeing the turn go silent and stall it.
        session = await asyncio.to_thread(build)
        # `ready` goes out at turn start, before any model call, and only when
        # the stdin reader above is there to take the lines it invites.
        addons.attach(session, announce=stdin is not None)
        # Fold in any attachments and project files cowork-server staged into
        # the workspace (read off the mount, so image bytes never crossed the
        # stdin wire). Plain string when there are none. The scan reads a
        # network mount, so it runs off the event loop like the build above.
        # Never fail the turn over this: degrade to the plain input if the
        # workspace can't be resolved or a file is bad.
        try:
            turn_content = await asyncio.to_thread(
                lambda: build_turn_content(resolve_trusted_workspace_path(), req.input)
            )
        except Exception:
            logger.warning("cloud turn: attachment augmentation failed; using plain input", exc_info=True)
            turn_content = req.input
        # Tool-call args accumulate here and ship once on tool_end, so the
        # wire carries one event per call instead of one per args token.
        # Accumulation stops at the wire cap — a runaway call can't grow
        # pod memory with args that would be clipped anyway.
        tool_args: dict[str, list[str]] = {}
        tool_args_len: dict[str, int] = {}
        last_progress_wire = 0.0
        # Build attribution rides the turn, not the session: cowork resolved it
        # per turn and only it knows the server version / install channel (this
        # image has no cowork-server). `surface` is handled on the session
        # config instead, so it is dropped here to avoid stamping it twice.
        # So are the account ids (ENG-2121): they ride the session config for
        # the analytics event, and the gateway already records the verified
        # user and org on the trace itself, so a client-supplied copy in
        # Langfuse-Metadata would only be a second, weaker source.
        # Observability only — a malformed block must never affect the turn.
        _trace_md = {
            str(k): str(v)
            for k, v in (req.trace or {}).items()
            if k not in _SESSION_CONFIG_TRACE_KEYS and v is not None
        } or None
        async for event in session.turn_stream(
            turn_content, trace_metadata=_trace_md, request_text=req.input
        ):
            if isinstance(event, StreamTextDelta):
                wire({"kind": "delta", "text": event.text or ""})
            # Step events go on the wire for cowork's thinking/steps UI;
            # stderr keeps the controller-log narration.
            elif isinstance(event, StreamToolUseStart):
                logger.info("tool call: %s", event.name)
                tool_args[event.id] = []
                wire({"kind": "tool_start", "id": event.id, "name": event.name})
            elif isinstance(event, StreamToolUseDelta):
                parts = tool_args.get(event.id)
                if parts is not None and tool_args_len.get(event.id, 0) < MAX_STEP_CHARS:
                    parts.append(event.json_delta)
                    tool_args_len[event.id] = (
                        tool_args_len.get(event.id, 0) + len(event.json_delta)
                    )
            elif isinstance(event, StreamToolUseEnd):
                args = "".join(tool_args.pop(event.id, []))
                tool_args_len.pop(event.id, None)
                wire({"kind": "tool_end", "id": event.id,
                      "args": args[:MAX_STEP_CHARS]})
            elif isinstance(event, StreamTaskProgress):
                logger.info("Turn progress", extra={"event": "turn_progress"})
                phase = event.phase or ""
                # A tool_progress line with an id is a step announcement: the
                # first one opens the renderer's step, every one is a step the
                # user must see (ENG-2981 — reasoning_start from the tool's own
                # LLM calls used to take the window and drop the line). A tool
                # emits a handful per run; one that streams many lines must use
                # the tool_peek phase instead, which this pod never relays.
                step_line = phase == "tool_progress" and bool(event.id)
                # Step-creating/closing phases and step lines must never be
                # dropped; the rest is rate-limited. `continuation` and
                # `handback` are exempt for a different reason: together they
                # tell a consumer whether the text that follows replaces the
                # answer or adds to it, and dropping either corrupts the answer
                # in one direction or the other. Both fire at most once per
                # continuation, so exempting them cannot flood.
                always = step_line or phase in (
                    "scratchpad_start", "scratchpad_done", "tool_done",
                    "continuation", "handback")
                now = time.monotonic()
                if always or now - last_progress_wire >= PROGRESS_WIRE_INTERVAL:
                    if not always:
                        last_progress_wire = now
                    wire({"kind": "progress", "phase": phase,
                          "message": (event.message or "")[:MAX_PROGRESS_CHARS],
                          "eta_seconds": event.eta_seconds,
                          "id": event.id, "ok": event.ok})
            elif isinstance(event, StreamToolResult):
                action = f" action={event.action}" if event.action else ""
                logger.info("tool result: %s%s (%d chars)",
                            event.name, action, len(event.content or ""))
                wire({"kind": "tool_result", "id": event.id, "name": event.name,
                      "action": event.action,
                      "content": _clip_result_content(event.content or "")})
            elif isinstance(event, StreamWebSources):
                # cowork shows them under the step that searched (ENG-6076).
                wire({"kind": "web_sources", **web_sources_wire(event)})
            elif isinstance(event, StreamBrowserSession):
                # cowork shows the browser beside the chat.
                logger.info("browser session opened: %s", event.session_id)
                line = {"kind": "browser", "session_id": event.session_id}
                if event.show:
                    line["show"] = True
                wire(line)
            elif isinstance(event, StreamContextCompacted):
                logger.debug("Context compacted", extra={"event": "context_compacted"})
                wire({"kind": "compacted", "message": event.message})
            elif isinstance(event, StreamAskUser):
                logger.info("ask_user question: %s", event.id)
                wire(ask_user_event(event))
            elif isinstance(event, StreamAskUserAnswered):
                logger.info("ask_user closed: %s status=%s", event.id, event.answer.status)
                wire(ask_user_answered_event(event, elicitor))
                if elicitor is not None:
                    elicitor.flush_deferred_rejections(event.id)
            elif isinstance(event, StreamComplete):
                logger.info("model response complete")
                # Round boundary: cowork's formatter separates rounds with a
                # paragraph break unless the round was truncated mid-sentence.
                wire({"kind": "round_end",
                      "stop_reason": event.response.stop_reason,
                      "had_tool_calls": bool(event.response.tool_calls)})
            elif isinstance(event, StreamServedModels):
                wire({"kind": "served_models", "calls": [list(call) for call in event.calls]})
            elif isinstance(event, StreamTurnEnded):
                logger.info("turn handed back: %s", event.ended_by)
                wire({"kind": "turn_ended", "ended_by": event.ended_by})
        # The turn no longer takes added messages; the ones the model never
        # saw go back to cowork, which runs them as the next task.
        addons.return_unread()
        await _settle_memory(session)
        forgets = drain_pending_forget(session)
        if forgets:
            # Before the terminal event: cowork removes these saved entries on
            # this event, then stops reading at the terminal one. Before memory
            # too, since cowork applies the two in order: the entries the turn
            # started with go first, and a line the turn saves again stays.
            logger.info("emitting %d memory removal(s)", len(forgets))
            for event in _forget_events(forgets):
                wire(event)
        entries = drain_pending_memory(session)
        if entries:
            # Before the terminal event: cowork persists on this, then stops reading.
            logger.info("emitting %d memory entr(ies)", len(entries))
            wire({"kind": "memory", "entries": entries})
        drafts = drain_pending_skills(session)
        if drafts:
            # Pre-terminal for the same reason as memory. Staged only — cowork
            # surfaces a card the user saves; nothing reaches their skill store.
            logger.info("emitting %d skill draft(s): %s",
                        len(drafts), ", ".join(d["slug"] for d in drafts))
            wire({"kind": "skill", "entries": drafts})
        connectors = drain_pending_connectors(session)
        if connectors:
            # Pre-terminal like skills, and staged the same way: cowork shows a
            # card the member saves. Ids only in the log; the rest is model text.
            logger.info("emitting %d connector draft(s): %s",
                        len(connectors), ", ".join(c["connector_id"] for c in connectors))
            wire({"kind": "connector", "entries": connectors})
        # Pre-terminal like memory and skills. Without this the pod compacts
        # every turn and throws the result away: the host owns history, so it
        # must be told which seeded messages the summary now covers.
        #
        # `getattr`: cowork and anton deploy independently, and a session double
        # (or a build predating `last_compaction`) must no-op here, not raise.
        compaction = getattr(session, "last_compaction", None)
        if compaction:
            logger.info("emitting compaction covering %d seeded message(s)",
                        compaction["covered_through"])
            wire({"kind": "compaction",
                  "summary": compaction["summary"],
                  "covered_through": compaction["covered_through"]})
        # Pre-terminal for the same reason as memory and skills: cowork stops
        # reading the stream at the terminal event.
        #
        # `turn_messages` reads every list the turn wrote to, so a turn that
        # compacted or hard-truncated mid-turn sends its rows too, beside the
        # compaction frame above. The failure paths below never reach this
        # line, so a failed or torn-down turn degrades to text-only replay.
        # Guarded: a session double without `turn_messages` skips capture and
        # the turn degrades the same way.
        if hasattr(session, "turn_messages"):
            turn_slice = session.turn_messages()
            # Drop this turn's user input (and anything before the first
            # assistant message) so the slice starts where the model replied.
            while turn_slice and (
                not isinstance(turn_slice[0], dict)
                or turn_slice[0].get("role") != "assistant"
            ):
                turn_slice = turn_slice[1:]
            rows = split_turn_into_rows(turn_slice)
            if rows:
                logger.info("emitting %d turn-history row(s)", len(rows))
                wire({"kind": "history", "rows": rows})
        # Before the terminal: the browser tidy asks its decision with the
        # turn key, which the host revokes once `turn_completed` arrives.
        # Bounded by TIDY_TIMEOUT_S and never raises; close() then skips it.
        await tidy_after_turn(session)
        logger.info("cloud turn completed")
        completed = {"kind": "turn_completed"}
        # The folders this turn's tools and cells touched, so the host stats
        # only those at turn end instead of the whole artifacts folder. Left
        # out, and the host then diffs the whole folder, when the session
        # keeps no such record (`getattr`: a session double), when a snapshot
        # around a cell could not read the folder, and when the list is
        # longer than the host reads.
        touched = getattr(session, "artifacts_touched", None)
        complete = getattr(session, "artifacts_touched_complete", False)
        if touched is not None and complete is True and len(touched) <= MAX_ARTIFACTS_TOUCHED:
            completed[ARTIFACTS_TOUCHED_KEY] = sorted(touched)
        wire(completed)
        terminal_emitted = True
    except Exception as exc:
        # ProviderErrorFilter omits provider bodies from diagnostics; the wire is unchanged.
        logger.exception("cloud turn failed", extra={"event": "turn_failed", "reason": "execution_failed"})
        failed = {"kind": "turn_failed", "error": _scrub(exc)}
        # A billing stop's reset instant rides beside the string, so the host
        # can say when the limit lifts. `reset_at` is already a normalized
        # ISO-8601 instant (`parse_reset_at`), or None when the gateway sent
        # no instant that parses, and then the key is left off.
        if isinstance(exc, MindsHubBillingStop) and exc.reset_at:
            failed["reset_at"] = exc.reset_at
        # A spent budget's scope rides the same way, so the host can say whose budget it is.
        if isinstance(exc, BudgetExceededError) and exc.budget_scope:
            failed["budget_scope"] = exc.budget_scope
        if isinstance(exc, BudgetExceededError) and exc.budget_period:
            failed["budget_period"] = exc.budget_period
        if isinstance(exc, BudgetExceededError) and exc.budget_model:
            failed["budget_model"] = exc.budget_model
        # Name the spent plan window and the tier that covers the model on the failure frame.
        if isinstance(exc, WindowAllowanceExhaustedError) and exc.window:
            failed["window"] = exc.window
        if isinstance(exc, ModelNotInTierError) and exc.required_tier:
            failed["required_tier"] = exc.required_tier
        # Balance use turned off points the host at the setting, not at adding funds.
        if isinstance(exc, (WindowAllowanceExhaustedError, ModelNotInTierError)) and exc.balance_use:
            failed["balance_use"] = exc.balance_use
        with contextlib.suppress(Exception):
            addons.return_unread()  # before the terminal: cowork stops reading at it
        if elicitor is not None:
            # No `ask_user_answered` will follow now; cowork stops reading at the terminal.
            with contextlib.suppress(Exception):
                elicitor.flush_deferred_rejections()
        wire(failed)
        terminal_emitted = True
    finally:
        if elicitor is not None:
            elicitor.close()  # wakes any open question
        if preview_checks is not None:
            preview_checks.close()  # a check still waiting reads as unanswered
        if host_tools is not None:
            host_tools.close()  # a call still waiting reads as unanswered
        # No terminal yet = BaseException/teardown path; emit one (guarded — a
        # broken pipe here must not mask the original error).
        if not terminal_emitted:
            logger.warning("cloud turn ended without a terminal event; emitting turn_failed")
            with contextlib.suppress(Exception):
                addons.return_unread()
            with contextlib.suppress(Exception):
                # Shaped like a scrubbed exception ("TypeName: message"), same as
                # UNRESPONSIVE_WORKER_ERROR on the cowork-server side, so
                # remote_turn_error can classify it instead of discarding it for
                # the fully generic message — a bare sentence with no colon reads
                # as an unrecognized type name and gets thrown away.
                wire({"kind": "turn_failed",
                      "error": "TurnInterrupted: The turn ended unexpectedly. Please try again."})
        hb.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await hb
        if session is not None:
            await _close(session)
        # After close, so none of this turn's cells still reads it. Not tied to
        # the session: a build that raised after staging leaves none to close.
        remove_staged_skills()


def main(argv: list[str] | None = None) -> int:
    # Before the request is read: it carries the turn's credentials, and cell
    # code runs as this process's user. A turn the launcher hands to the
    # resident already has this; one exec'd directly has not, since exec resets it.
    if sys.platform == "linux":
        try:
            forbid_same_user_access()
        except OSError as exc:
            return refuse_turn(exc, "cloud turn")
    with _isolated_protocol_stdout() as emit:
        # A private reader over a dup of fd 0, never `sys.stdin` (why: see the
        # cloud_turn/stdin.py docstring).
        stdin = open(os.dup(0), "rb")
        # Then point fd 0 itself at /dev/null, so no child process spawned
        # during the turn inherits the answer pipe and swallows an answer line.
        devnull = os.open(os.devnull, os.O_RDONLY)
        os.dup2(devnull, 0)
        os.close(devnull)
        raw_line = stdin.readline(MAX_REQUEST_BYTES + 1).decode("utf-8", errors="replace")
        asyncio.run(stream_turn(raw_line, emit, stdin=stdin))
    return 0


if __name__ == "__main__":
    sys.exit(main())
