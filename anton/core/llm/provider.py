from __future__ import annotations

import json
import logging
import os
import re
import weakref
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, NamedTuple

import httpx2

from .call_usage import (
    CallStart, ProviderUsageRecord, artifact_agent_id, artifact_usage, current_usage_observer,
    emit_usage, local_request_id, new_attempt_id, observe_usage, provider_reply_id, usage_role,
)
from .tracing import TraceContext, get_call_role, get_trace_context

if TYPE_CHECKING:
    from anton.core.interaction.elicit import AskAnswer, AskRequest


# Turns on one `llm_usage` log line per model call, for an eval that reads the
# host's log instead of Langfuse. Off by default: production logs nothing new.
USAGE_LOG_ENV = "ANTON_USAGE_LOG"
_usage_logger = logging.getLogger("anton.usage")


def usage_log_enabled() -> bool:
    return os.environ.get(USAGE_LOG_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def log_usage_record(record: dict) -> None:
    # default=str: an odd value from a host or an SDK must not fail the call.
    _usage_logger.info("llm_usage %s", json.dumps(record, separators=(",", ":"), default=str))


def log_background_done(trace: TraceContext) -> None:
    """Mark that a turn's end-of-turn work has finished, so an eval stops waiting for its usage.

    One line per turn that wrote a `turn_cost` line. The trace is passed in, not
    read: a late finalizer of an abandoned turn runs in another context.
    """
    record = {"conversation": trace.session_id, "turn": (trace.metadata or {}).get("turn")}
    _usage_logger.info("usage_background_done %s", json.dumps(record, separators=(",", ":"), default=str))


def _usage_record(*, role: str | None, model: str | None, served_model: str | None,
                  input_tokens: int, output_tokens: int, cache_read: int,
                  cache_creation: int, image_input: int = 0, image_output: int = 0) -> dict:
    """One call's usage, named by the conversation, turn and tags of the current trace.

    An image call's image tokens ride as ``image_input`` / ``image_output``,
    present only when non-zero, so a chat call's record is unchanged.
    """
    ctx = get_trace_context()
    metadata = (ctx.metadata or {}) if ctx else {}
    images = {
        key: value
        for key, value in (("image_input", image_input), ("image_output", image_output))
        if value
    }
    return {
        # End-of-turn work runs detached from the session, its conversation in the metadata.
        "conversation": (ctx.session_id or metadata.get("conversation_id")) if ctx else None,
        "turn": metadata.get("turn"),
        "tags": list(ctx.tags) if ctx else [],
        "role": role,
        "model": model,
        "served_model": served_model,
        "input": input_tokens,
        "output": output_tokens,
        "cache_read": cache_read,
        "cache_creation": cache_creation,
        **images,
    }


def scratchpad_usage_record(sent: object) -> dict | None:
    """The record for a usage line a scratchpad sent, or None when it is not a JSON object.

    The pad runs cell code, so the host names the conversation, turn and tags from
    its own trace and keeps only counts, models and role from what the pad sent.
    """
    if not isinstance(sent, dict):
        return None

    def count(key: str) -> int:
        value = sent.get(key)
        valid = isinstance(value, int) and not isinstance(value, bool) and value >= 0
        return value if valid else 0

    def text(key: str) -> str | None:
        value = sent.get(key)
        return value if isinstance(value, str) else None

    return _usage_record(
        role=text("role"), model=text("model"), served_model=text("served_model"),
        input_tokens=count("input"), output_tokens=count("output"),
        cache_read=count("cache_read"), cache_creation=count("cache_creation"),
        image_input=count("image_input"), image_output=count("image_output"),
    )


# Providers hold an HTTP pool. Unclosed, httpx2 prints a traceback when the
# event loop finalizes its async generators, so entry points that own the loop
# drain this registry before it dies. Weak refs: long-lived hosts that consume
# anton as a library (cowork-server) build providers per turn and never drain,
# so strong refs would pin every provider and its pool for the process
# lifetime. A provider collected before the drain hands its pool to the GC —
# the pre-registry behavior, and silent while the loop is still running.
_LIVE_PROVIDERS: weakref.WeakSet[LLMProvider] = weakref.WeakSet()


def register_provider(provider: LLMProvider) -> None:
    _LIVE_PROVIDERS.add(provider)


def unregister_provider(provider: LLMProvider) -> None:
    """Drop a closed provider so the exit drain does not close it twice."""
    _LIVE_PROVIDERS.discard(provider)


async def close_live_providers() -> None:
    providers = list(_LIVE_PROVIDERS)
    _LIVE_PROVIDERS.clear()
    for provider in providers:
        try:
            await provider.aclose()
        except Exception:
            pass  # a cleanup-only failure must not break shutdown; cancellation propagates


def _is_upstream_asyncgen_noise(context: dict) -> bool:
    """One known upstream error, matched narrowly.

    httpx2 abandons httpcore2's byte-stream ``__aiter__`` generators
    (``PoolByteStream``, ``HTTP11ConnectionByteStream``, ...) when a response
    is closed mid-body — every SSE stream ends this way — and at loop shutdown
    the ``athrow(GeneratorExit)`` trips httpcore2's ``safe_async_iterate``:
    RuntimeError("generator didn't stop after athrow()"). Present through
    httpcore2 2.12; harmless — the pool is already closed — but it prints a
    traceback on every clean exit. Matched by the generator's source file, not
    its class name: which stream class is left abandoned varies run to run.
    """
    exc = context.get("exception")
    agen = context.get("asyncgen")
    code = getattr(agen, "ag_code", None)
    return (
        isinstance(exc, RuntimeError)
        and "didn't stop after athrow" in str(exc)
        and "httpcore2" in getattr(code, "co_filename", "")
    )


def install_asyncgen_noise_filter() -> None:
    """Silence the upstream error above on the running loop.

    Everything else still reaches the default handler. Callers that own their
    event loop (CLI entry points) install this; a host with its own exception
    handler is left alone.
    """
    import asyncio

    loop = asyncio.get_running_loop()
    if loop.get_exception_handler() is not None:
        return

    def _handler(loop, context):
        if _is_upstream_asyncgen_noise(context):
            return
        loop.default_exception_handler(context)

    loop.set_exception_handler(_handler)


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]
    # Populated only when the streamed tool-call arguments couldn't be
    # parsed as JSON (truncation mid-string, missing comma, etc.). The
    # session dispatcher reads this *before* invoking the handler — if
    # set, it short-circuits with a synthetic tool_result that asks the
    # LLM to re-emit the call with a complete body, instead of letting
    # the handler run with `input={}` and produce a confusing
    # "missing required field" trail. See `safe_parse_tool_input`.
    parse_error: str | None = None
    # True when the arguments JSON was malformed but the repair pass in
    # `safe_parse_tool_input` salvaged a parseable dict, so `parse_error` is
    # None and the handler *would* run. The dict is syntactically valid and
    # semantically unfinished: the repair closes an open string or brace, it
    # cannot invent the argument the model never emitted. Read in two places —
    # `usable_tool_call`, to retry a round the output cap cut off, and
    # `damaged_tool_call_result`, which refuses the call outright.
    repaired: bool = False


@dataclass
class Usage:
    """Token usage for one LLM call, normalized across providers (ENG-1288).

    Component semantics are UNIFORM regardless of provider:
    - ``input_tokens``: fresh (non-cached) prompt tokens only. Anthropic's
      ``input_tokens`` already excludes cache activity; OpenAI's
      ``prompt_tokens`` INCLUDES cached tokens, so the OpenAI provider
      subtracts ``cached_tokens`` out — without that, the same call would
      report different components depending on the wire format.
    - ``cache_read_tokens`` / ``cache_creation_tokens``: prompt tokens served
      from / written to the provider prompt cache. Both are populated on the
      OpenAI dialect too — our gateway publishes
      ``prompt_tokens_details.{cached_tokens, cache_write_tokens}`` — and are
      subtracted out of ``prompt_tokens`` by ``_split_cached_input``. A
      third-party endpoint that omits either field reports 0 for it.
    - Total context for a call = input + cache_read + cache_creation
      (cache tokens ARE context; dropping them understates a warm-cache
      call by ~10x).
    - ``image_input_tokens`` / ``image_output_tokens``: an image call's image
      tokens (reference images in, the picture out). Zero on chat calls. On
      an image call ``input_tokens`` / ``output_tokens`` are its TEXT tokens
      only, so nothing is counted twice — the split MindsHub bills by.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    context_pressure: float = 0.0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    image_input_tokens: int = 0
    image_output_tokens: int = 0
    reasoning_tokens: int = 0
    web_search_requests: int = 0
    request_id: str | None = None
    served_model: str | None = None
    timestamp: datetime | None = None
    latency_ms: int = 0
    gateway_session_id: str | None = None
    # A provider can accept a call without returning its final usage. Diagnostic logs
    # can retain observed counts, while a host pricing the call must treat them as partial.
    final_usage: bool = True
    attempt_id: str | None = None

    def finish(self, started: CallStart, *, reply_id: object = None, gateway_session_id: str | None = None) -> None:
        """Record when the attempt began and how long it took to deliver its usage."""
        self.attempt_id = started.attempt_id
        self.latency_ms = started.elapsed_ms()
        self.timestamp = started.timestamp
        self.request_id = provider_reply_id(reply_id)
        self.gateway_session_id = gateway_session_id

    @property
    def context_tokens(self) -> int:
        """Total prompt-side tokens the call carried (all three components)."""
        return self.input_tokens + self.cache_read_tokens + self.cache_creation_tokens


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    stop_reason: str | None = None
    #: The model the provider reported SERVING this response (`model` on the
    #: SDK response / stream), not the id anton requested. MindsHub resolves
    #: aliases server-side (`mindshub_air` → `gpt-5.6-luna`) and echoes the
    #: resolved id here; local servers echo their own name. None when the
    #: provider omitted it. Feeds the RUNTIME IDENTITY prompt block (ENG-1638).
    model: str | None = None
    #: Native web tools the MindsHub gateway dropped from this request (`web_search`, `web_fetch`).
    dropped_web_tools: frozenset[str] = frozenset()
    #: The web sources the provider's native search reported for this call, as
    #: `StreamWebSources` events (a streamed call yields them instead). Read by
    #: the scratchpad's web_search(), which reports them to the host.
    web_sources: tuple[StreamWebSources, ...] = ()


@dataclass
class StreamTextDelta:
    text: str


@dataclass
class StreamToolUseStart:
    id: str
    name: str


@dataclass
class StreamToolUseDelta:
    id: str
    json_delta: str


@dataclass
class StreamToolUseEnd:
    id: str


@dataclass
class StreamComplete:
    response: LLMResponse


@dataclass
class StreamTaskProgress:
    """Progress event from agent task execution (planning, building, executing).

    `id` carries the originating tool_use id when this progress event is a
    scratchpad phase marker (e.g. `scratchpad_start` / `scratchpad_done`), a
    generic streaming tool's `tool_progress` marker, or that same tool's
    closing `tool_done` marker (see `ToolRegistry.dispatch_tool_stream`,
    `anton/core/tools/registry.py`). The frontend correlates the event to the
    specific step it advances; without it, multi-cell turns where the LLM
    queued several tool calls before execution would patch the wrong step
    (always the last one in the array).

    `ok` carries the tool's success/failure verdict on a `tool_done` marker
    for a generic tool — same tri-state as `ToolOutcome.ok` (`anton/core/
    tools/registry.py`): `None` when the handler hasn't declared a verdict
    (legacy/unclassified), `True`/`False` otherwise. A handler exception
    always forces `False` regardless of what it would have otherwise been.
    Without this, every consumer that renders `tool_done` as "done" (CLI
    activity line, cowork's step UI) has no way to tell a failed tool call
    from a successful one — the CLI printed a green checkmark for a tool
    that raised, because `tool_done` firing was the only signal it had, and
    it always fires now (ENG-763's own reliability fix made this reachable —
    see PR #304 review). Unset (`None`) on every other phase.
    """

    phase: str
    message: str
    eta_seconds: float | None = None
    id: str | None = None
    ok: bool | None = None


@dataclass
class StreamToolResult:
    """Tool result that should be displayed to the user (e.g. scratchpad dump).

    `id` is the originating tool_use id. Required so the frontend can
    correlate this result to the specific step that emitted the call —
    when a turn has multiple tool calls, all start/end events fire
    upfront (during the LLM stream) and only THEN do results arrive
    sequentially. Patching by "the last scratchpad step" silently
    misattributes the output of cell A to cell B.
    """
    name: str
    content: str
    action: str | None = None  # Relevant only for scratchpad tool calls.
    id: str | None = None


@dataclass
class StreamContextCompacted:
    """Notification that context was compacted to free up space."""

    message: str


@dataclass
class StreamAskUser:
    """A question the user must answer before the turn can continue.

    ``id`` is the question id the host echoes back with the answer, and an
    opaque correlation/dedup key as far as the host is concerned: a minted
    uuid, prefixed by origin (``ask:``, ``path:``). It is deliberately NOT the
    originating ``tool_use.id``, which a tool handler cannot see —
    ``dispatch_tool`` passes only the tool name and input.
    """

    id: str
    request: AskRequest


@dataclass
class StreamAskUserAnswered:
    """Retires a previously published question.

    Emitted so a client replaying the buffer from the start does not show
    live buttons on a question that was already answered.
    """

    id: str
    answer: AskAnswer


@dataclass
class StreamReasoningDelta:
    """A chunk of the model's own extended-thinking/reasoning text.

    NOT part of the final answer — Anthropic's `thinking_delta` content
    blocks (surfaced via `output_config.effort`'s adaptive thinking) and
    OpenAI's `response.reasoning_summary_text.delta` Responses-API events
    both map to this. Kept distinct from `StreamTextDelta` so the harness
    layer can route it to a separate "current thought" channel instead of
    the persisted answer body.
    """

    text: str


@dataclass
class StreamBrowserSession:
    """The browser tool opened (or reopened) the user's browser session.

    Hosts show the browser beside the chat so the user can watch and take
    over: the Cowork desktop app shows its own browser, and the web app mints
    a viewer link for the session with the person's own credential. The
    event carries the session id only, never a link or a key. Emitted out of
    band through ``session.emit``; ``tool_use_id`` is not known to the
    handler, so hosts correlate by ``session_id``.

    ``show`` asks the host to open its browser pane beside the chat now, even
    when the user's setting keeps the browser hidden until it is needed.
    """

    session_id: str
    show: bool = False


@dataclass
class StreamServedModels:
    """The models that answered a turn's calls, sent once before the turn ends.

    ``calls`` holds ``(role, requested model, answering model)`` triples, the
    latest occurrence last, so a host can name the model that wrote the reply
    (the last ``planning`` entry) even when a router picked it.
    """

    calls: tuple[tuple[str, str, str], ...]


@dataclass
class StreamWebToolsDropped:
    """The gateway dropped these native web tools (``web_search``, ``web_fetch``).

    Sent before any output. The session consumes it; a host that streams a provider itself must handle it.
    """

    tools: frozenset[str]


@dataclass
class StreamWebSources:
    """Web pages a search found, for hosts that show them as sources.

    ``tool_use_id`` is the step that searched: the call of the fallback
    ``web_search`` tool, the scratchpad cell that called ``web_search()``, or
    the provider's own id for a native search inside a model call (Anthropic's
    ``server_tool_use`` id, OpenAI's ``web_search_call`` id); None when the
    provider names no search. Each source is ``{"url", "title", "snippet",
    "published_date"}``, at most ``MAX_WEB_SOURCES`` per event, snippets at
    most ``MAX_WEB_SOURCE_SNIPPET`` characters. ``cited_urls`` are the URLs the
    model's text cited (native citations or annotations), possibly empty.

    Display only: the model never sees it, and a host that doesn't know it
    ignores it. Build one with ``anton.core.llm.web_sources.web_sources_event``,
    which normalizes the fields and never raises.
    """

    tool_use_id: str | None
    query: str | None
    sources: list[dict]
    cited_urls: list[str] = field(default_factory=list)


@dataclass
class StreamTurnEnded:
    """Last event of a turn that handed back before finishing.

    `ended_by` is the turn's `TurnCost.ended_by` (e.g. `spend_ceiling`,
    `round_cap`). Not sent for a completed, cancelled or failed turn.
    """

    ended_by: str


StreamEvent = (
    StreamTextDelta
    | StreamToolUseStart
    | StreamToolUseDelta
    | StreamToolUseEnd
    | StreamComplete
    | StreamTaskProgress
    | StreamToolResult
    | StreamContextCompacted
    | StreamAskUser
    | StreamAskUserAnswered
    | StreamReasoningDelta
    | StreamBrowserSession
    | StreamServedModels
    | StreamWebToolsDropped
    | StreamWebSources
    | StreamTurnEnded
)


def _try_repair_tool_json(raw: str):
    """Permissive recovery pass for malformed streamed tool-call JSON.

    Many failures we see in practice are simple truncations: the model
    was cut off mid-call by a token cap and we ended up with a
    missing closing bracket / quote / comma. Brute-forcing a clean
    parse covers the easy cases without dragging in a heavyweight
    repair library:

      • Trim trailing junk after the last balanced point.
      • Close any unterminated string with a `"`.
      • Append `]` / `}` to balance open `[` / `{`.

    Returns ``(parsed_dict, was_truncated)`` on success, or None if even
    the repaired string is unparseable. Never raises. The two recovery
    branches mean different things to the caller:

    - synthetic closers → the body ended mid-value, so an argument the
      model meant to send is missing or cut short (``was_truncated``).
    - trailing junk after a balanced top-level object → every argument
      arrived; only the tail is garbage.
    """
    if not raw:
        return None
    import json as _json

    s = raw.strip()
    # Track the bracket / brace stack and whether we're inside a
    # quoted string. The stack is only `{` and `[`. Backslash escapes
    # inside strings are honoured so `"\""` doesn't fool us.
    stack: list[str] = []
    in_string = False
    escape = False
    last_safe = 0  # index of the last '}' or ']' that closed back to depth 0
    for i, ch in enumerate(s):
        if in_string:
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch in "{[":
            stack.append(ch)
            continue
        if ch in "}]":
            if stack and ((ch == "}" and stack[-1] == "{") or (ch == "]" and stack[-1] == "[")):
                stack.pop()
                if not stack:
                    last_safe = i + 1
            else:
                # Mismatched closer — bail out, can't recover.
                return None

    # Try the simplest repair first: close the open string + open
    # containers in reverse order, drop a stray trailing comma. Only
    # attempt it when something was actually left open — with nothing to
    # close, the body is a complete value plus junk, which belongs to the
    # `last_safe` branch below and is not a truncation.
    if in_string or stack:
        repaired = s
        if in_string:
            repaired += '"'
        # Strip trailing comma just before the synthetic closers, which is
        # the most common shape of "model was cut off after a comma".
        repaired = repaired.rstrip().rstrip(",")
        for opener in reversed(stack):
            repaired += "}" if opener == "{" else "]"

        try:
            parsed = _json.loads(repaired)
            return (parsed, True) if isinstance(parsed, dict) else None
        except _json.JSONDecodeError:
            pass

    # Fall back to "everything up to the last fully-balanced close" —
    # works when the model emitted a complete top-level object plus
    # garbage. Only useful when last_safe > 0.
    if last_safe > 0:
        try:
            parsed = _json.loads(s[:last_safe])
            return (parsed, False) if isinstance(parsed, dict) else None
        except _json.JSONDecodeError:
            pass
    return None


def safe_parse_tool_input(raw_json: str) -> tuple[dict, str | None, bool]:
    """Parse the JSON body of a streamed `tool_use` call without
    crashing the turn when the assembled body is malformed.

    Anthropic + OpenAI both stream a tool call's input as a sequence
    of `input_json_delta` / `function.arguments` chunks that the
    provider client concatenates and `json.loads` at the end of the
    block. In long conversations, the model can be cut off mid-JSON
    (token cap, context overflow, network drop) so the assembled
    string is truncated — `}` missing, a string left unclosed,
    `[` with nothing after it. Calling `json.loads` then raises
    `JSONDecodeError`, the streaming pipeline tears down, and the
    user sees an opaque "JSON delimiter error" from the tool layer.

    Recovery cascades through three steps:

      1. Strict `json.loads`. Almost every well-formed call lands here.
      2. Permissive repair pass (`_try_repair_tool_json`) — closes
         unterminated strings, balances brackets, drops trailing
         commas. Catches the common "cut off mid-token" shape.
      3. Empty dict + `parse_error` populated.

    Returns ``(parsed_dict, parse_error_or_None, was_repaired)``. The
    session dispatcher reads ``parse_error`` to decide whether to
    invoke the tool handler (parse_error is None) or short-circuit
    with a structured tool_result that asks the LLM to re-emit the
    call (parse_error is set). ``was_repaired`` marks the truncating
    half of step 2 — a body that ended mid-value, as opposed to a
    complete object with junk after it, which parses to every argument
    the model sent and stays dispatchable. The dict is then parseable
    but built from an incomplete body, so a caller that
    knows *why* the body was cut — the session, which can see the
    round hit its output cap — can retry the round instead of running
    a handler on arguments the model never finished. Either way this
    function never raises.
    """
    if not raw_json:
        return {}, None, False
    import json as _json
    import logging as _logging

    try:
        parsed = _json.loads(raw_json)
    except _json.JSONDecodeError as exc:
        # Try the repair pass before giving up entirely. Either way the log
        # names the decoder's message and position, never the arguments: they
        # are model-authored and can hold SQL values or credentials. The
        # exception stays out of the args too, because its `doc` is the whole
        # raw body. Streamed deltas can split a surrogate pair, and
        # "surrogatepass" counts a lone half instead of raising.
        raw_bytes = len(raw_json.encode("utf-8", "surrogatepass"))
        repair = _try_repair_tool_json(raw_json)
        if repair is not None:
            repaired, truncated = repair
            _logging.getLogger(__name__).info(
                "Tool-use input JSON was malformed (%s: line %d column %d (char %d)) "
                "but repaired successfully. Raw bytes: %d, truncated: %s.",
                exc.msg, exc.lineno, exc.colno, exc.pos, raw_bytes, truncated,
            )
            return repaired, None, truncated
        _logging.getLogger(__name__).warning(
            "Tool-use input JSON was malformed and unrecoverable "
            "(%s: line %d column %d (char %d)). Raw bytes: %d",
            exc.msg, exc.lineno, exc.colno, exc.pos, raw_bytes,
        )
        return {}, str(exc), False
    # Anthropic occasionally emits a top-level scalar (e.g. a string
    # for a single-arg tool); coerce to a dict so callers always see
    # the same shape. Treat as a parse error so the dispatcher asks
    # for a re-emit instead of running the handler with an empty dict.
    if not isinstance(parsed, dict):
        return {}, f"tool input was not a JSON object (got {type(parsed).__name__})", False
    return parsed, None, False


#: Name given to a replayed tool call the provider never named (ENG-2420).
#: History items must carry one — the Responses API declares ``name`` required
#: — and a name outside the CURRENT tool list already replays fine: anton
#: rebuilds its tool list every round (``_build_tools()`` in the session's tool
#: loop, so `recall_skill` can add tools mid-turn), which means a call to a
#: tool that is no longer offered is an ordinary, working shape in history.
UNNAMED_REPLAYED_TOOL = "unavailable_tool_call"


def usable_call_id(value: object) -> bool:
    """True when `value` can be replayed as a tool-call handle.

    Non-empty *string*, not merely truthy: a dict or list id is valid JSON and
    passes a truthiness check, then fails much later and much less legibly.
    Both provider APIs use string ids, so the strictness costs nothing. Same
    test cowork-server's `sanitize_turn_history_rows` applies to pod rows.
    """
    return isinstance(value, str) and bool(value)


def ensure_replayable_tool_call(tc: ToolCall) -> ToolCall:
    """Return `tc` with anything that cannot be replayed made replayable.

    ENG-2420: the readers can build a call with an empty `id`. Three provider
    shapes reach it, and only the first is the one the bug was filed for — a
    `function_call_arguments.delta` with no preceding `output_item.added`; an
    `output_item.added` that DOES arrive carrying a blank `call_id`; and an
    item labelled as something other than `function_call`. The last two never
    touch the buffer path, so guarding that path alone would miss them.

    Every *yield* in the readers was already guarded on a truthy id. Only the
    append that builds the turn's result was not, so an id-less call escaped
    into `session.history`, and the next request serialised it back out
    verbatim (``"call_id": block["id"]``). The provider then rejects the whole
    request — ``400 Invalid 'input[N].call_id': empty string`` — on that turn
    and on every later turn of the conversation, which never recovers on its
    own: the only trimming path anton has runs on a caught
    `ContextOverflowError` or on pressure computed from a successful
    response's usage, and a 400 produces neither.

    **Salvage, never drop**, and both halves matter:

    - An unusable **id** is replaced with a minted one. The call then
      dispatches normally and its `tool_result` pairs with the minted id.
    - An unusable **name** is replaced with `UNNAMED_REPLAYED_TOOL`, which
      restores the pre-fix behaviour for that shape: the registry raises
      ``Tool ... not found``, the dispatcher turns that into an ordinary
      ``Tool 'x' failed`` tool_result, and the model re-emits the call inside
      the same turn. Dropping it instead looked tidier and was worse — the
      three non-streaming paths call `raise_on_empty_response`
      (`anthropic.py`, and both OpenAI ones) but the streaming paths do not,
      so a dropped sole call ends a streaming turn silently with no error at
      all. That is the failure this function exists to avoid, so it must not
      introduce it through the name (review: pnewsam on #471).

    Returning unconditionally is deliberate: it is what keeps this layer, the
    read-time repair in `repair_replayed_tool_ids`, and the session/boot belts
    agreeing about the same two fields. They disagreed in the first revision
    and a stored ``{"id": "call_x", "name": ""}`` block slipped through all
    three.

    The minted id is random (`call_anton_*`) because it is minted ONCE, at
    generation, and then persisted with the rest of this turn's rows. The
    read-time repair uses a different prefix (`call_repaired_*`) and a
    deterministic id, because it re-runs on every load and is never written
    back — a random id there would change the replayed prefix every turn and
    miss the prompt cache. The two prefixes also make it obvious in a log
    which layer fixed a given call.
    """
    import logging as _logging
    import uuid as _uuid

    log = _logging.getLogger(__name__)

    if not usable_call_id(tc.id):
        was = tc.id
        # Mutated in place: every caller constructs the ToolCall immediately
        # before this call, and the readers already mutate one after the fact
        # (`tool_calls[-1].repaired = True` on the Anthropic max_tokens path).
        tc.id = f"call_anton_{_uuid.uuid4().hex}"
        log.warning(
            "ENG-2420: tool call %r arrived with an unusable id (%r); minted %s "
            "so the call can still run and replay.",
            tc.name, was, tc.id,
        )

    if not usable_call_id(tc.name):
        was = tc.name
        tc.name = UNNAMED_REPLAYED_TOOL
        log.warning(
            "ENG-2420: tool call %s arrived with an unusable name (%r); renamed "
            "to %r so it fails as a normal tool_result the model can recover "
            "from, instead of vanishing from the turn.",
            tc.id, was, tc.name,
        )

    return tc


def damaged_tool_call_result(tc: ToolCall) -> dict | None:
    """The `tool_result` to answer an unfinished tool call with, or None.

    None means the call is intact and may be dispatched. Two shapes are not:

    - ``parse_error`` — the arguments couldn't be parsed at all (a cut
      mid-string, a missing comma).
    - ``repaired`` — they parsed only after the repair pass closed an open
      string or brace, so the dict is valid JSON built from a body the model
      never finished. It cannot contain the argument that never arrived, and
      running a handler on it acts on half a request.

    Answering with a `tool_result` keeps the recovery inside the tool_use /
    tool_result protocol the model already understands, so no caller needs a
    retry of its own. Lives next to `safe_parse_tool_input`, which produces the
    two flags, and is shared by every tool loop — the session's streaming and
    non-streaming ones, and `agentic_loop` in the scratchpad subprocess — so a
    damaged call is refused identically whichever one runs.
    """
    if not (tc.parse_error or tc.repaired):
        return None
    reason = (
        f"failed to parse: {tc.parse_error}"
        if tc.parse_error
        else "arrived incomplete — the body ended mid-value and was only closed "
             "off by a repair pass, so at least one argument is missing or cut short"
    )
    return {
        "type": "tool_result",
        "tool_use_id": tc.id,
        "content": (
            f"Tool call arguments {reason}. This is most often a token-cap "
            "truncation mid-call. Re-emit this call with a complete, valid JSON "
            "body; if an argument was large, make it smaller or split the work "
            "across several calls."
        ),
        # cowork-server's figure sources skip any history result marked
        # is_error, since its text is anton's, not the tool's output.
        "is_error": True,
    }


_CONTEXT_WINDOWS: list[tuple[str, int]] = [
    # Anton defaults (exact model IDs first)
    ("claude-sonnet-4-6", 200_000),
    ("claude-haiku-4-5-20251001", 200_000),
    # Claude families
    ("claude-opus-4", 200_000),
    ("claude-sonnet-4", 200_000),
    ("claude-haiku-4", 200_000),
    ("claude-3", 200_000),
    ("claude-", 200_000),
    # OpenAI families
    ("gpt-5", 400_000),
    ("gpt-4.1", 1_000_000),
    ("gpt-4o", 128_000),
    ("gpt-4", 128_000),
    ("o3", 200_000),
    ("o1", 200_000),
]
_DEFAULT_CONTEXT_WINDOW = 128_000


def context_window(model: str) -> int:
    """Return ``model``'s context window in tokens.

    First match wins — the table is ordered specific-first. An unknown model
    gets the conservative default rather than an error: a low guess only
    understates pressure, raising would break every turn on a newer model id.
    """
    for prefix, size in _CONTEXT_WINDOWS:
        if model.startswith(prefix):
            return size
    return _DEFAULT_CONTEXT_WINDOW


def compute_context_pressure(model: str, input_tokens: int | None) -> float:
    """Return input_tokens / context_window as a 0.0–1.0 float.

    ``input_tokens`` may be ``None``: some providers omit a usage count for
    tool-augmented responses (e.g. the MindsHub passthrough returns
    ``usage.input_tokens = None`` on web-search responses). Treat a missing
    count as no measurable pressure rather than crashing on ``None / int``.
    """
    if not input_tokens:  # None or 0 → no measurable pressure
        return 0.0
    return min(input_tokens / context_window(model), 1.0)


class ContextOverflowError(Exception):
    """Raised when the LLM rejects a request due to context length exceeded."""

    def __init__(self, message: str, input_tokens: int = 0, limit: int = 0):
        super().__init__(message)
        self.input_tokens = input_tokens
        self.limit = limit


class TokenLimitExceeded(Exception):
    """Raised when the LLM returns 429 due to billing/token limits."""


def parse_reset_at(value: object) -> str | None:
    """``value`` as a normalized ISO-8601 instant, or ``None`` when it is not one.

    An instant needs a UTC offset: a naive timestamp names a different moment
    in every timezone, so a card that counted down to it would be wrong for
    most readers. Anything else (a non-string, junk, an HTTP-date) is dropped
    rather than passed on, because every consumer would have to re-validate it.
    The result is ``datetime.isoformat()``'s extended form, which a browser's
    ``Date`` parses; Python accepts compact forms that it does not.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.isoformat()


class MindsHubBillingStop(TokenLimitExceeded):
    """The MindsHub authorization gate refused a request on billing grounds.

    Base of the six billing denials the gate names; only the subclasses are raised,
    by :func:`mindshub_billing_stop`. Subclassing ``TokenLimitExceeded`` keeps
    every existing catch working: the no-retry re-raise in
    ``ChatSession.turn_stream``, the verifier's ``_DENIED_VERDICT_ERRORS`` latch
    (both ``anton/core/session.py``), and cowork-server's
    ``is_token_limit_error``. Parts of it survive a hosted turn's
    ``turn_failed`` frame (``cloud_turn.__main__.stream_turn``): the subclass
    NAME, as the ``"TypeName: message"`` string ``_scrub`` puts in ``error``,
    ``reset_at``, as its own key when the gateway sent one, a budget stop's
    ``budget_scope`` and ``budget_period``, a plan-window stop's ``window`` and
    a model-tier stop's ``required_tier``, likewise, and either plan stop's
    ``balance_use``.

    ``reason`` is the gate's code, ``status_code`` the HTTP status (``None`` for
    a denial inside an open stream, which has no error status), and
    ``reset_at`` the instant the limit lifts when the gateway sent one that
    parses (see :func:`parse_reset_at`).
    """

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        status_code: int | None = None,
        reset_at: str | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.status_code = status_code
        self.reset_at = parse_reset_at(reset_at)


class WalletEmptyError(MindsHubBillingStop):
    """402 ``wallet_empty``: the wallet cannot pay for the requested model.

    Per auth's ``resolve_model_access`` (``auth/entitlements/services/access.py``)
    a free-bucket model with allowance left is served regardless of the wallet,
    so this fires for a priced model, or for the free one once its allowance is
    spent by an org that has a payment method.
    """


class AllowanceExhaustedError(MindsHubBillingStop):
    """429 ``included_allowance_exhausted``: the org has no free allowance left.

    Per the same ``resolve_model_access``, only an org with no confirmed
    payment method gets this. It fires both for an org that spent its free
    allowance and for one that never had a free allowance. The gateway sends
    ``reset_at`` for when the allowance refills, when auth supplies one; for an
    org that never had an allowance it sends none.
    """


class WindowAllowanceExhaustedError(MindsHubBillingStop):
    """429 ``window_allowance_exhausted``: a subscription plan's rolling window is spent.

    The Plus/Pro counterpart of :class:`AllowanceExhaustedError`, shaped like
    it: the gateway sends ``reset_at`` (when the spent window frees up) on the
    ``X-MindsHub-Reset-At`` header and ``x-should-retry: false``, and it fires
    only when the wallet cannot pay either. ``window`` is which window is spent,
    ``5h`` or ``7d``, from the body's top-level field, or ``None`` when the
    gateway named none. Adding credit lifts it at once. ``balance_use`` is
    ``"off"`` when the subscriber turned off paying beyond the plan, else ``None``.
    """

    def __init__(
        self, message: str, *, window: str | None = None, balance_use: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(message, **kwargs)
        self.window = window
        self.balance_use = balance_use


class ModelNotInTierError(MindsHubBillingStop):
    """403 ``model_not_in_tier``: the plan's allowance does not cover the model.

    Fires only when the wallet cannot pay for the model either, so upgrading to
    ``required_tier`` or adding credit lifts it. No administrator refused the
    model, which is what tells it apart from :class:`ModelRestrictedError`.
    ``required_tier`` is the tier whose allowance covers the model (``plus`` or
    ``pro``), from the body's top-level field, or ``None`` when the gateway
    named none. The gateway sends no ``reset_at``. ``balance_use`` is as on
    :class:`WindowAllowanceExhaustedError`.
    """

    def __init__(
        self, message: str, *, required_tier: str | None = None,
        balance_use: str | None = None, **kwargs: Any,
    ) -> None:
        super().__init__(message, **kwargs)
        self.required_tier = required_tier
        self.balance_use = balance_use


class FreeServingPausedError(MindsHubBillingStop):
    """429 ``free_air_daily_spend_fuse_exceeded``: free serving is paused fleet-wide.

    The gateway's daily free-serving budget tripped. The caller did nothing
    unusual, and adding credit lifts it at once. ``reset_at`` is the end of the
    UTC day. Waiting inside a turn cannot help, so it is a billing stop, never
    a transient retry.
    """


class BudgetExceededError(MindsHubBillingStop):
    """402 ``budget_exceeded``: a budget with a hard cap is spent.

    The gate refuses paid requests until the budget's UTC period resets or an
    admin raises it; credit does not lift it. The gateway sends no ``reset_at``.
    ``budget_scope`` is whose budget it is (``org``, ``workspace``, ``api_key``,
    ``team``, ``user``, ``all_members`` or a newer one), as the gateway named it,
    or ``None`` when it named none. ``budget_period`` is ``day``, ``month``,
    ``year`` or ``None``. ``budget_model`` is a per-model budget's alias, or ``None``.
    """

    def __init__(
        self,
        message: str,
        *,
        budget_scope: str | None = None,
        budget_period: str | None = None,
        budget_model: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(message, **kwargs)
        self.budget_scope = budget_scope
        self.budget_period = budget_period
        self.budget_model = budget_model


class ProviderAuthError(ConnectionError):
    """Raised when a provider rejects its credential with HTTP 401.

    The type distinguishes an authentication refusal from unrelated
    ``ConnectionError`` failures. It remains a ``ConnectionError`` subclass so
    in-process callers written against the previous 401 mapping keep working.
    The client stamps ``role`` on a terminal refusal so hosts can attribute
    the recovery action to the provider that actually failed. A refusal is
    terminal after a failed confirmation, or immediately when a stream has
    emitted an event and replay would duplicate output.
    """

    def __init__(self, message: str, *, role: str | None = None):
        super().__init__(message)
        self.role = role


class StructuredOutputError(ValueError):
    """Raised when a forced-tool-call structured-output call yields no usable call.

    ``truncated`` says whether a retry can help: ``True`` means the
    ``max_tokens`` budget ran out before a usable call existed; ``False`` means
    the provider errored, refused, or returned nothing, and a bigger budget
    won't fix it. See `structured.looks_truncated` for how that's decided.

    ``reached_tool_call`` splits the truncated case into the two cures, which
    otherwise look identical in a log and pull in opposite directions:

    - ``False`` — the model narrated in plain ``content`` and never got to the
      call. Measured on the MindsHub aliases in 2026-07, when ``mindshub_air``
      served Kimi K2.6: they did this deterministically under a tight budget
      (ENG-1081). Those aliases have since been repointed and none of them
      narrates now (ENG-1687), so treat this branch as covering BYOK and local
      models rather than any particular alias. The cure is a bigger budget.
    - ``True`` — the call started and the budget ran out inside its JSON
      arguments. A bigger budget only helps until the payload grows again; the
      cure is a smaller response (ENG-1523).

    The flag is meaningful on NON-truncated errors too — it is computed from
    whether the response carried any tool call, independent of truncation. There
    it separates a model that answered in prose instead of calling the tool
    (``False``) from one whose call the schema rejected (``True``); the verifier
    reports that split as ``:no_call`` / ``:unusable_call`` (ENG-1858).

    Subclasses ``ValueError`` so call sites catching the documented ``ValueError``
    from ``generate_object``/``generate_object_code`` keep working.
    """

    def __init__(
        self,
        message: str,
        *,
        truncated: bool = False,
        output_tokens: int = 0,
        max_tokens: int = 0,
        stop_reason: str | None = None,
        reached_tool_call: bool = False,
    ):
        super().__init__(message)
        self.truncated = truncated
        self.output_tokens = output_tokens
        self.max_tokens = max_tokens
        self.stop_reason = stop_reason
        self.reached_tool_call = reached_tool_call


class TransientProviderError(ConnectionError):
    """Raised when the provider fails in a way that a retry might fix.

    Covers provider/infra-side hiccups — an ``overloaded_error``/``api_error``
    event (including the mid-stream case that arrives inside an HTTP-200 stream,
    see ENG-673), a 5xx, a 429 without a billing code, a dropped connection, or
    a truncated stream. The session loop backs off and retries these within a
    bounded budget; distinct from auth/quota/model-gate failures, which are
    permanent for the identical request and must fail fast.

    Subclasses ConnectionError so legacy call sites that only know the
    ConnectionError mapping keep working unchanged.
    """

    def __init__(
        self, message: str, *, provider: str = "", code: str | None = None,
        retry_after: float | None = None, session_backoff: bool = True,
        model: str = "", status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.code = code
        self.retry_after = retry_after
        # The HTTP status this was classified FROM, when there was one
        # (ENG-1361). `code` cannot carry it: a downstream conversion to
        # ProviderOverloadedError needs `code` for the card vocabulary, so the
        # originating status would otherwise be lost before it reaches
        # telemetry. None for a mid-stream failure (the status was 200) and for
        # a connection error (no response at all) — those are genuinely absent,
        # not unknown.
        self.status_code = status_code
        # The model that was in flight when this failed — so a downstream
        # ProviderOverloadedError names the ACTUAL model (planning OR coding),
        # not whatever the session defaults to (ENG-673).
        self.model = model
        # Whether the SESSION should spend its backoff budget on this (ENG-673).
        # True for failures that had NO prior retry — a mid-stream error (arrives
        # inside an HTTP-200 stream), a dropped connection, or a truncated stream.
        # False for request-time HTTP errors (real 4xx/5xx): the SDK already
        # retried those with backoff, so the session fails fast (still with the
        # honest typed message) instead of stacking another 30s on top.
        self.session_backoff = session_backoff


def log_transient_provider_error(*, logger: logging.Logger, error: TransientProviderError) -> None:
    """Log classified retry metadata without provider bodies or exception text.

    Provider error bodies can echo credentials, prompts and tool arguments, and
    a Responses failure builds its TransientProviderError from the body's own
    `code`. So the line names a code only from the closed transient vocabulary
    and logs `unrecognized` for anything else.
    """
    logger.warning(
        "transient provider error error_code=%s status=%s retry_after=%s session_backoff=%s",
        _loggable_transient_code(code=error.code), _log_status(status=error.status_code),
        error.retry_after, error.session_backoff,
    )


# `http_<status>` exactly as classify_transient mints it: a 5xx status in ASCII
# digits. provider_failure_kind matches codes against it, so analytics and the
# log line accept the same shapes.
_MINTED_HTTP_CODE = re.compile(r"http_5[0-9]{2}")


def _loggable_transient_code(*, code: object) -> str:
    """Return `code` when it is a transient code anton mints, else `unrecognized`.

    Only an exact str counts: a subclass could override `__eq__` to match the
    vocabulary or `__str__` to render other text in the log line.
    """
    return code if type(code) is str and provider_failure_kind(code) else "unrecognized"


def _log_status(*, status: object) -> int | str:
    """An HTTP status for a log line: a real status code, else `unknown`."""
    return status if type(status) is int and 100 <= status <= 599 else "unknown"


# Transport errors a stream raises while its body is read. The SDKs wrap
# transport failures only while they open the request; once the 200 is in,
# a dying connection surfaces as the raw httpx2 error and the SDK never
# retried it. Providers catch it next to the SDK's own connection error.
STREAM_DROP_ERROR = httpx2.TransportError


def is_stream_drop(exc: BaseException) -> bool:
    """True for a connection that died after the response started.

    Providers raise ``connection_error`` for every lost connection and set
    ``session_backoff`` only once the stream has started, so a failure to
    connect never matches.
    """
    return (
        isinstance(exc, TransientProviderError)
        and exc.code == "connection_error"
        and exc.session_backoff
    )


class ProviderOverloadedError(ConnectionError):
    """Terminal form of a transient failure: the retry budget was exhausted.

    Carries the failing ``model`` + ``provider`` so cowork-server can render the
    ``provider_overloaded`` card (the MindsHub cross-provider-failover nudge).
    Typed consumers read ``code``/``model``/``provider``; it subclasses
    ConnectionError for legacy call sites.
    """

    def __init__(
        self, message: str, *, provider: str = "", model: str = "",
        code: str = "provider_overloaded", retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.code = code
        # Seconds the server said to wait, when it said so (ENG-1537). Set only
        # on the rate-limit exhaustion path, where the wait was skipped or ran
        # out and the card needs to name the interval rather than say
        # "a moment".
        self.retry_after = retry_after


# Body ``error.type``/``error.code`` values that mean "provider is momentarily
# failing" — retryable. The mid-stream overload arrives with one of these inside
# an HTTP-200 stream (ENG-673), so classification must read the body, not status.
_TRANSIENT_ERROR_TYPES = frozenset(
    {"overloaded_error", "overloaded", "api_error", "server_error", "service_unavailable"}
)

_MINDSHUB_BILLING_URL = "https://console.mindshub.ai/settings/organization/billing"
_MINDSHUB_BILLING_CTA = f"Add credits at {_MINDSHUB_BILLING_URL} to continue."
# Credits do not lift a budget, so its stop points at the Budgets tab instead.
# ``from`` lets the console count the visit as coming from a budget denial.
_MINDSHUB_BUDGET_URL = f"{_MINDSHUB_BILLING_URL}?tab=budgets&from=budget_denial"
_MINDSHUB_BUDGET_CTA = f"An organization owner or admin can raise it at {_MINDSHUB_BUDGET_URL}."
# A workspace or key budget may be managed below the org, so its hint names no role.
_MINDSHUB_SCOPED_BUDGET_CTA = f"An administrator can raise it at {_MINDSHUB_BUDGET_URL}."
# A spent plan window lifts on its own too, so its hint offers waiting.
_MINDSHUB_WINDOW_CTA = (
    f"Add credits at {_MINDSHUB_BILLING_URL} to continue now, or wait for it to reset."
)
# A model outside the plan's tier: credit pays for it, and so does a higher tier.
_MINDSHUB_TIER_CTA = (
    f"Upgrade your plan or add credits at {_MINDSHUB_BILLING_URL} to continue."
)
# With balance use off, credit alone does not help: the setting has to be on.
# The body does not say whether the wallet is empty, so both name funds as a maybe.
_MINDSHUB_BALANCE_USE_URL = f"{_MINDSHUB_BILLING_URL}?highlight=balance-use"
# Kept short: the cloud turn cuts error text at 300 characters.
_MINDSHUB_WINDOW_BALANCE_USE_CTA = (
    f"Turn on balance use at {_MINDSHUB_BALANCE_USE_URL} (and add credits if empty), or wait for it to reset."
)
_MINDSHUB_TIER_BALANCE_USE_CTA = (
    f"Upgrade, or turn on balance use at {_MINDSHUB_BALANCE_USE_URL} (and add credits if empty)."
)


class _BillingStopKind(NamedTuple):
    """Which typed error a gate billing code raises, and what its message says."""

    error_type: type[MindsHubBillingStop]
    what: str
    cta: str = _MINDSHUB_BILLING_CTA
    # The HTTP statuses the gate sends this code on. Any other status carrying
    # the code is not the gate's denial and maps to no stop.
    statuses: tuple[int, ...] = (402, 429)


# The MindsHub authorization gate's billing deny codes:
# ``wallet_empty`` rides a 402; ``included_allowance_exhausted`` and
# ``free_air_daily_spend_fuse_exceeded`` ride a 429. All three stop only an org
# whose wallet cannot pay, and all three are permanent for the identical request
# inside a turn: they belong on a billing card, never in the retry loop. The
# fuse resets at the end of the UTC day, which no retry budget waits out.
# ``budget_exceeded`` (402) is the one stop a funded wallet still gets: a spent
# hard-cap budget refuses paid requests until its period resets. The
# gate's velocity 429 (``rate_limited``) is NOT here on purpose: that one means
# "slow down", and stays transient.
#
# ``what`` never names how long the allowance window is: the window is auth's
# configuration, and copy that stated it would go stale the day it changed.
# The allowance copy does not say the allowance was used up either: the gate
# sends the same code to an org that never had a free allowance at all.
#
# The subscription plans add two stops, both sent only when the wallet cannot
# pay: ``window_allowance_exhausted`` (429, a rolling plan window is spent,
# ``x-should-retry: false``) and ``model_not_in_tier`` (403, the plan's
# allowance does not cover the model). Their ``what`` here is the
# fallback for a body that names no ``window`` / ``required_tier``;
# :func:`mindshub_billing_stop` words it from those fields when they arrive.
_MINDSHUB_BILLING_STOPS: dict[str, _BillingStopKind] = {
    "wallet_empty": _BillingStopKind(
        WalletEmptyError, "your MindsHub credits are used up."),
    "included_allowance_exhausted": _BillingStopKind(
        AllowanceExhaustedError, "you have no free MindsHub Air allowance left."),
    "free_air_daily_spend_fuse_exceeded": _BillingStopKind(
        FreeServingPausedError,
        "free MindsHub Air is paused for everyone until the daily budget resets."),
    "budget_exceeded": _BillingStopKind(
        BudgetExceededError,
        "a MindsHub spending budget is used up.",
        _MINDSHUB_BUDGET_CTA),
    "window_allowance_exhausted": _BillingStopKind(
        WindowAllowanceExhaustedError,
        "your MindsHub plan's allowance is used up.",
        _MINDSHUB_WINDOW_CTA),
    "model_not_in_tier": _BillingStopKind(
        ModelNotInTierError,
        "your MindsHub plan does not cover this model.",
        _MINDSHUB_TIER_CTA,
        statuses=(403,)),
}
# The plan windows a ``window_allowance_exhausted`` body may name, as copy words them.
_PLAN_WINDOW_WORDS = {"5h": "5-hour", "7d": "weekly"}
# A tier as a ``model_not_in_tier`` body may name it. A newer tier passes
# unnamed in the copy; only the ones below get a display name.
_PLAN_TIER_PATTERN = re.compile(r"[a-z][a-z0-9_]{0,31}")
_PLAN_TIER_NAMES = {"plus": "Plus", "pro": "Pro"}
# Whose budget a spent stop names, per scope; any other scope reads "a".
_BUDGET_SCOPE_OWNER = {
    "org": "your organization's",
    "workspace": "this workspace's",
    "api_key": "this API key's",
    "team": "your team's",
    "user": "your",
    "all_members": "your",
}
_BUDGET_PERIOD_ADJECTIVE = {"day": "daily", "month": "monthly", "year": "yearly"}
_BUDGET_SCOPE_PATTERN = re.compile(r"[a-z_]{1,32}")
_WALLET_DENIAL_CODES = frozenset(_MINDSHUB_BILLING_STOPS)


# Hosts that ARE the MindsHub gateway. Only a response from one of these may
# select a billing verdict — see :func:`origin_is_known_third_party` (ENG-1693).
#
# VERIFIED COMPLETE for every host MindsHub ITSELF serves (review question on
# #363, checked 2026-08-18 against the terraform host inventory, which is the
# source of truth for zones and certs). Deliberately not the broader claim
# "every host that can serve a gateway billing denial" — see the relay note
# below, where that is false by design. Two apexes cover the served set because
# every environment and vanity host is a subdomain of one of them:
# prod `api.mindshub.ai`, `api.staging.mindshub.ai`, `api.dev.mindshub.ai`,
# per-PR envs `api-pr<N>.dev.mindshub.ai`, and the white-label surfaces
# `llm.mdb.ai`, `llm.staging.mdb.ai`, vanity hosts under `*.mdb.ai` and `*.dev.mdb.ai`,
# `view.mindshub.ai`. Terraform declares no other apex zone, and the wildcards
# `*.mindshub.ai` / `*.mdb.ai` cover anything added later under them. The
# positive cases are pinned in tests/test_status_error_mapper.py so this
# paragraph cannot quietly go stale.
#
# A RELAY in front of MindsHub is the known, accepted exception: a corporate
# proxy that forwards our denials resolves its own host, so a GENUINE
# out-of-credits denial arriving through one loses the credits card and
# ENG-1169's symptom returns for that shape. That is a decision, not an
# oversight — a spoofed billing card asks the user for money, a spoofed wait
# does not, which is why `_velocity` is ungated and this is not. Recorded on
# ENG-1693 under "Accepted tradeoff". If relayed MindsHub ever becomes a
# supported deployment the remedy is a CONFIGURABLE trusted-host list, never a
# looser match here.
#
# `4nton.ai` is a real production zone and is DELIBERATELY absent: it serves
# agent provisioning and per-instance hosts (`sp_<hash>.4nton.ai`,
# `cw-<id>.4nton.ai`) plus artifact publishing, never LLM inference. If an
# inference endpoint is ever routed onto it, it MUST be added here — otherwise a
# genuine out-of-credits denial from that host silently degrades to generic copy
# and reopens ENG-1169's user-visible bug. Failing closed is the right default;
# this note exists so the cost of that default is not discovered in production.
_MINDSHUB_HOSTS = ("mindshub.ai", "mdb.ai")


def is_mindshub_host(host: str | None) -> bool:
    """Whether ``host`` is the MindsHub gateway or one of its subdomains.

    Deliberately NOT the ``"mindshub.ai" in base_url`` substring test used
    elsewhere in this package for flavour detection and trace-header opt-in.
    That form is fine for choosing an API dialect and unfit for a trust
    decision: ``mindshub.ai.evil.com`` satisfies it. This matches the exact
    domain or a dot-delimited subdomain of it, so an attacker cannot buy a
    name that merely contains ours.
    """
    if not host:
        return False
    h = str(host).strip().lower().rstrip(".")
    return any(h == d or h.endswith("." + d) for d in _MINDSHUB_HOSTS)


def response_origin_host(exc: BaseException) -> str | None:
    """Hostname the failing request was sent to, or ``None`` if unknowable.

    ``httpx.Response.url`` is a property that RAISES when no request is
    attached, so this cannot be a bare ``getattr`` chain.

    Falls back to the exception's OWN ``request``, which is what makes this
    work on the mid-stream lane. A mid-stream failure surfaces as a bare
    ``openai.APIError`` — constructed as ``APIError(message, request, body=…)``,
    so it has **no** ``.response`` but does carry ``.request`` with the real
    URL. Reading only ``.response`` made the gate silently inert exactly where
    an attacker has the freest hand: answering 200 and smuggling the wallet
    code into an SSE frame is the remote's choice, not a quirk of our plumbing.
    """
    resp = getattr(exc, "response", None)
    try:
        url = None
        if resp is not None:
            # BOTH `httpx.Response.url` and `httpx.Response.request` are
            # properties that RAISE RuntimeError when no request is attached, and
            # `getattr(resp, name, None)` does NOT rescue that — getattr's
            # default only covers AttributeError. Either one reaching the outer
            # handler returned None, i.e. "origin unknown", a state this gate
            # deliberately TRUSTS — so a request-less response shadowed a
            # foreign host sitting on `exc.request`. Each read is contained
            # individually so the next fallback stays reachable.
            #
            # The review nit on #363 named `.url`; `.request` has the identical
            # trap, and guarding only `.url` still failed the test below.
            try:
                url = resp.url
            except Exception:
                url = None
            if url is None:
                try:
                    url = resp.request.url
                except Exception:
                    url = None
        if url is None:
            url = getattr(getattr(exc, "request", None), "url", None)
        if url is None:
            return None
        host = getattr(url, "host", None)
        if not host:
            from urllib.parse import urlparse

            host = urlparse(str(url)).hostname
    except Exception:
        return None
    return str(host).lower() if host else None


def origin_is_known_third_party(exc: BaseException) -> bool:
    """Whether this failure provably came from somewhere that is NOT our gateway.

    Three-valued on purpose, mirroring cowork-server's gate (ENG-1686): it
    answers "do we KNOW it was someone else", so an unknown origin stays
    trusted rather than being treated as hostile. A real SDK error always
    carries its request, so every genuine HTTP response resolves a host;
    unknown origin means a synthetic or mid-stream error, which no remote
    server can choose.

    Used to stop a BYOK endpoint selecting a MindsHub billing verdict by
    echoing our private ``X-MindsHub-Reason`` header or wallet ``code``
    (ENG-1693). NOT used in :func:`classify_transient`'s wallet check — see
    the comment there.
    """
    return origin_is_known_third_party_host(response_origin_host(exc))


def origin_is_known_third_party_host(host: str | None) -> bool:
    """Host-level form of :func:`origin_is_known_third_party`."""
    return host is not None and not is_mindshub_host(host)


@dataclass(frozen=True)
class ErrorBodyFields:
    """The fields the error mappers read off one level of a provider error body.

    Each value is what the wire sent under that key, or ``None`` when the key
    is absent. Nothing is coerced: an endpoint can send a list or a number
    where a string belongs, so each reader keeps its own type check.
    """

    code: object = None
    type: object = None
    message: object = None
    param: object = None
    detail: object = None
    deny_detail: object = None
    budget_scope: object = None
    budget_period: object = None
    budget_model: object = None
    window: object = None
    required_tier: object = None
    balance_use: object = None
    status: object = None

    @classmethod
    def from_dict(cls, fields: dict) -> ErrorBodyFields:
        return cls(
            code=fields.get("code"),
            type=fields.get("type"),
            message=fields.get("message"),
            param=fields.get("param"),
            detail=fields.get("detail"),
            deny_detail=fields.get("deny_detail"),
            budget_scope=fields.get("budget_scope"),
            budget_period=fields.get("budget_period"),
            budget_model=fields.get("budget_model"),
            window=fields.get("window"),
            required_tier=fields.get("required_tier"),
            balance_use=fields.get("balance_use"),
            status=fields.get("status"),
        )


@dataclass(frozen=True)
class ProviderErrorBody:
    """A provider error body, parsed once in both of its dialects.

    The OpenAI SDK peels the ``error`` envelope before it stores the body
    (``openai/_client.py`` does ``body.get("error", body)``), so the fields sit
    at the top level there. The Anthropic SDK, and a proxy that delivers the
    wire shape unmodified, keep them inside ``error``. ``top`` is the top level
    and ``envelope`` the ``error`` object. Each reader picks its own order,
    because the orders differ per field and per mapper. The Anthropic
    top-level ``type`` is always ``"error"``, for one, so the Anthropic mapper
    reads ``type`` off the envelope first.

    ``has_envelope`` says whether ``error`` was an object at all. Without one,
    ``envelope`` is all ``None``, and :func:`classify_transient` reads the top
    level as the error object instead.
    """

    top: ErrorBodyFields
    envelope: ErrorBodyFields
    has_envelope: bool

    @classmethod
    def parse(cls, body: object) -> ProviderErrorBody:
        """``body`` split into its two levels. Anything but a dict parses as empty."""
        top = body if isinstance(body, dict) else {}
        envelope = top.get("error")
        has_envelope = isinstance(envelope, dict)
        return cls(
            top=ErrorBodyFields.from_dict(top),
            envelope=ErrorBodyFields.from_dict(envelope if has_envelope else {}),
            has_envelope=has_envelope,
        )

    @property
    def code(self) -> object:
        """``code``, top level first, then the envelope.

        :func:`classify_transient` does not use this: when there is an
        envelope, it reads the code off the envelope alone.
        """
        return self.top.code or self.envelope.code


def wallet_denial_code(body: Any) -> str | None:
    """The M3 gate's billing code carried in an error body, if any.

    One of ``wallet_empty``, ``included_allowance_exhausted``,
    ``free_air_daily_spend_fuse_exceeded``, ``budget_exceeded``,
    ``window_allowance_exhausted`` or ``model_not_in_tier`` (the keys of
    ``_MINDSHUB_BILLING_STOPS``). Reads ``code`` from both dialects — the
    SDK-unwrapped top level (OpenAI SDK peels the ``error`` envelope, ENG-747)
    and the wire envelope (Anthropic SDK / proxies that deliver it unmodified).
    Detection is code-exact on purpose: BYOK 402s (e.g. OpenRouter's
    insufficient-credits 402) carry no such code and must stay generic — the
    remedy there is the user's own provider billing, not MindsHub credits.
    """
    code = ProviderErrorBody.parse(body).code
    # isinstance first: `in` on a frozenset HASHES the value, so a hostile/buggy
    # endpoint sending a list `code` would otherwise TypeError the classifier
    # (every other wire-value membership check in these mappers uses tuples).
    return code if isinstance(code, str) and code in _WALLET_DENIAL_CODES else None


def _response_header(exc: BaseException, name: str) -> str:
    """Header ``name`` off the response ``exc`` carries, or ``""`` without one.

    A bare mid-stream ``openai.APIError`` has no ``.response`` at all, and a
    header value is always a string on a real response, so anything else reads
    as absent.
    """
    resp = getattr(exc, "response", None)
    if resp is None:
        return ""
    value = resp.headers.get(name, "")
    return value if isinstance(value, str) else ""


def mindshub_billing_stop(
    *, exc: BaseException, body: Any, status_code: int | None,
) -> MindsHubBillingStop | None:
    """The typed billing stop for a MindsHub gate denial, or ``None`` if ``exc`` is not one.

    Shared by both provider mappers and the OpenAI mid-stream lanes, so the
    subclass, its copy and the origin gate are decided in one place. The caller
    raises the result ``from exc``.

    The reason comes from the body code (both dialects, see
    :func:`wallet_denial_code`) or, for a body that lost its code, the
    ``X-MindsHub-Reason`` header. ``reset_at`` comes only from the
    ``X-MindsHub-Reset-At`` header: the OpenAI SDK keeps just the ``error``
    envelope of the body, so the gateway's top-level ``reset_at`` field is gone
    by the time the error gets here.

    A provably foreign origin gets ``None`` whatever it carries (see
    :func:`origin_is_known_third_party`). On a BYOK endpoint the whole response
    is third-party controlled, and a spoofed billing card asks the user for
    money. cowork-server cannot refuse it later. Its ``friendly_turn_error``
    (``cowork/handlers/turn_errors.py``) origin-gates only its own reads of
    the reason header and the body code. A later rung, ``is_token_limit_error``,
    is an isinstance check with no origin gate, so it catches any
    ``TokenLimitExceeded`` anton raises. The origin check has to happen here.

    ``status_code`` is the HTTP error status, which must be one the gate sends
    that code on (``_BillingStopKind.statuses``: 402 or 429, and 403 for
    ``model_not_in_tier``); ``None`` means a denial inside an already-open
    stream, which has no error status to check.

    A plan-window stop carries the body's ``window`` and a model-tier stop its
    ``required_tier``, read from ``body`` and then from the response's own JSON
    (:func:`_response_body`); each is ``None`` when the gateway named none that
    this reads. Either plan stop also carries ``balance_use``, only ever ``"off"``.
    """
    if origin_is_known_third_party(exc):
        return None
    if status_code is not None and status_code not in (402, 403, 429):
        return None
    reason = wallet_denial_code(body)
    if reason is None:
        header_reason = _response_header(exc, "x-mindshub-reason")
        if header_reason in _MINDSHUB_BILLING_STOPS:
            reason = header_reason
    if reason is None:
        return None
    kind = _MINDSHUB_BILLING_STOPS[reason]
    if status_code is not None and status_code not in kind.statuses:
        return None
    what = kind.what
    cta = kind.cta
    extra: dict[str, Any] = {}
    levels: tuple[ErrorBodyFields, ...] = ()
    if kind.error_type in (WindowAllowanceExhaustedError, ModelNotInTierError):
        # Reading order: ``body`` (both dialects), then the response's own JSON.
        sent = ProviderErrorBody.parse(body)
        wire = _response_body(exc)
        levels = (sent.top, sent.envelope, wire.top, wire.envelope)
        # Only the exact "off" counts; anything else keeps the credit copy.
        if any(f.balance_use == "off" for f in levels):
            extra["balance_use"] = "off"
    if kind.error_type is WindowAllowanceExhaustedError:
        window = next(
            (f.window for f in levels if isinstance(f.window, str) and f.window in _PLAN_WINDOW_WORDS),
            None,
        )
        if window is not None:
            what = f"your MindsHub plan's {_PLAN_WINDOW_WORDS[window]} allowance is used up."
        extra["window"] = window
        if extra.get("balance_use"):
            cta = _MINDSHUB_WINDOW_BALANCE_USE_CTA
    if kind.error_type is ModelNotInTierError:
        tier = next(
            (f.required_tier for f in levels
             if isinstance(f.required_tier, str) and _PLAN_TIER_PATTERN.fullmatch(f.required_tier)),
            None,
        )
        name = _PLAN_TIER_NAMES.get(tier or "")
        if name is not None:
            what = f"your MindsHub plan does not cover this model; it needs {name}."
        extra["required_tier"] = tier
        if extra.get("balance_use"):
            cta = _MINDSHUB_TIER_BALANCE_USE_CTA
    if kind.error_type is BudgetExceededError:
        scope = _budget_scope(exc, body)
        period = _budget_period(exc, body)
        model = _budget_model(exc, body)
        what = _budget_what(scope, period, model)
        if scope != "org":
            cta = _MINDSHUB_SCOPED_BUDGET_CTA
        extra["budget_scope"] = scope
        extra["budget_period"] = period
        extra["budget_model"] = model
    if status_code is None:
        lead = what[:1].upper() + what[1:]
    else:
        lead = f"Server returned {status_code}: {what}"
    return kind.error_type(
        f"{lead} {cta}",
        reason=reason,
        status_code=status_code,
        reset_at=_response_header(exc, "x-mindshub-reset-at"),
        **extra,
    )


def _response_body(exc: BaseException) -> ProviderErrorBody:
    """The response's own JSON, parsed like ``exc.body``; empty when there is none or it is unreadable.

    The OpenAI SDK keeps only the ``error`` envelope as ``exc.body``, which drops the
    top-level ``window``, ``required_tier`` and ``balance_use``. Never raises.
    """
    resp = getattr(exc, "response", None)
    try:
        payload = resp.json() if resp is not None else None
    except Exception:
        payload = None
    return ProviderErrorBody.parse(payload)


def _budget_scope(exc: BaseException, body: Any) -> str | None:
    """The spent budget's scope: the ``X-MindsHub-Budget-Scope`` header, else ``budget_scope`` in the body."""
    parsed = ProviderErrorBody.parse(body)
    for value in (_response_header(exc, "x-mindshub-budget-scope"), parsed.top.budget_scope,
                  parsed.envelope.budget_scope):
        # Passed through unjudged, but only as a short identifier.
        if isinstance(value, str) and _BUDGET_SCOPE_PATTERN.fullmatch(value):
            return value
    return None


def _budget_period(exc: BaseException, body: Any) -> str | None:
    """The spent budget's period (``day``, ``month``, ``year``): the header, else the body."""
    parsed = ProviderErrorBody.parse(body)
    for value in (_response_header(exc, "x-mindshub-budget-period"), parsed.top.budget_period,
                  parsed.envelope.budget_period):
        if isinstance(value, str) and value in _BUDGET_PERIOD_ADJECTIVE:
            return value
    return None


# A catalog alias as the gateway sends it: header-safe, no spaces.
_BUDGET_MODEL_PATTERN = re.compile(r"[A-Za-z0-9._:/-]{1,128}")


def _budget_model(exc: BaseException, body: Any) -> str | None:
    """A per-model budget's alias: the ``X-MindsHub-Budget-Model`` header, else the body."""
    parsed = ProviderErrorBody.parse(body)
    for value in (_response_header(exc, "x-mindshub-budget-model"), parsed.top.budget_model,
                  parsed.envelope.budget_model):
        if isinstance(value, str) and _BUDGET_MODEL_PATTERN.fullmatch(value):
            return value
    return None


def _budget_what(scope: str | None, period: str | None, model: str | None = None) -> str:
    """The stop's lead: whose budget, its period and its model when known."""
    owner = _BUDGET_SCOPE_OWNER.get(scope or "", "a")
    adjective = _BUDGET_PERIOD_ADJECTIVE.get(period or "")
    budget = f"{adjective} MindsHub spending budget" if adjective else "MindsHub spending budget"
    if model:
        budget = f"{budget} for {model}"
    return f"{owner} {budget} is used up."


def mindshub_model_restriction(
    *, exc: BaseException, body: Any, status_code: int, model: str,
) -> ModelRestrictedError | ZdrRestrictedError | WorkspaceReadOnlyError | None:
    """The typed error for a gateway 403 caused by an org admin's model rule, or ``None``.

    A ``zdr_restricted`` detail (zero data retention rules the model out) gets
    :class:`ZdrRestrictedError` the same way, and a ``workspace_read_only`` detail
    (the key's owner may only view its workspace) gets :class:`WorkspaceReadOnlyError`.

    Shared by both provider mappers, so the carriers, the copy and the origin
    gate are decided in one place. The caller raises the result ``from exc``.

    The gateway puts ``permission_denied`` on ``error.code`` and
    ``X-MindsHub-Reason`` for every 403 it refuses, so neither one tells a
    model rule apart from a member whose role cannot run the product. The
    ``model_restricted`` deny detail does. The gateway sends it twice: as the
    ``X-MindsHub-Deny-Detail`` header, and as ``deny_detail`` inside the
    ``error`` object. Either copy is enough. ``body`` is read in both dialects,
    like :func:`wallet_denial_code`: the OpenAI SDK peels the ``error``
    envelope, so the field sits at the top level there, and the Anthropic SDK
    keeps the envelope.

    A provably foreign origin gets ``None`` whatever it carries (see
    :func:`origin_is_known_third_party`). On a BYOK endpoint the whole response
    is third-party controlled, and this copy tells the user that their own
    org's admin blocked the model.
    """
    if origin_is_known_third_party(exc) or status_code != 403:
        return None
    parsed = ProviderErrorBody.parse(body)
    carriers = (
        _response_header(exc, "x-mindshub-deny-detail"),
        parsed.top.deny_detail,
        parsed.envelope.deny_detail,
    )
    if _WORKSPACE_READ_ONLY in carriers:
        return WorkspaceReadOnlyError(
            "You can no longer use the MindsHub workspace this key belongs to "
            "(your access there is view-only or was removed), so it can't run models. "
            "Ask a workspace Admin for access, or use a key from another workspace."
        )
    if _ZDR_RESTRICTED in carriers:
        return ZdrRestrictedError(
            f"Zero data retention is on for your organization, so the model '{model}' "
            "isn't available. Choose another model in Settings.",
            model=model,
        )
    if _MODEL_RESTRICTED not in carriers:
        return None
    return ModelRestrictedError(
        f"An admin in your organization restricted the model '{model}'. "
        "Choose another model in Settings.",
        model=model,
    )


def retry_after_seconds(exc: BaseException) -> float | None:
    """Seconds from a response's ``Retry-After`` header, or ``None`` (ENG-1537).

    The MindsHub gateway sends this on the velocity 429 (``rate_limited``,
    `minds/inference/errors.py`) as integer seconds. Azure's ``retry-after-ms``
    is read first when present, since it is the precise interval.
    The HTTP-date form is legal but nothing in use emits it, and mis-reading a
    date as a number would produce an absurd delay, so an unparseable value is
    treated as absent: the caller then falls back to its own backoff curve.

    Negative and non-finite values are dropped for the same reason. Zero is
    meaningful ("retry now") and is preserved by the caller's ``> 0`` checks
    behaving as "no hint", which is the same outcome.
    """
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None)
    if headers is None:
        headers = getattr(exc, "headers", None)
    if headers is None:
        return None
    try:
        raw_ms = headers.get("retry-after-ms") or headers.get("Retry-After-Ms")
        raw = headers.get("retry-after") or headers.get("Retry-After")
    except Exception:
        return None
    # Azure sends the precise interval in milliseconds next to a rounded-up Retry-After.
    for value, scale in ((raw_ms, 1000), (raw, 1)):
        if value is None:
            continue
        try:
            secs = float(str(value).strip()) / scale
        except (TypeError, ValueError):
            continue  # HTTP-date form, or junk
        if secs == secs and secs not in (float("inf"), float("-inf")) and secs >= 0:
            return secs
    return None


def _rate_limited(
    *, provider: str, model: str, velocity_confirmed: bool,
    retry_after: float | None, status_code: int | None,
) -> TransientProviderError:
    """The rate-limit error, shared by the 429 classifier and the Responses one.

    Only a confirmed velocity limit earns the session wait and keeps the
    server's interval hint; see :func:`classify_transient`.
    """
    return TransientProviderError(
        f"{provider or 'The model provider'} is rate-limiting requests.",
        provider=provider, code="rate_limited",
        session_backoff=velocity_confirmed,
        retry_after=retry_after if velocity_confirmed else None,
        model=model, status_code=status_code,
    )


def classify_transient(
    status_code: int | None,
    body: Any,
    *,
    provider: str = "",
    model: str = "",
    retry_after: float | None = None,
    velocity_confirmed: bool = False,
) -> "TransientProviderError | None":
    """Arm A of the transient classifier (see ENG-673): inspect an
    ``APIStatusError``'s status + body and return a ``TransientProviderError`` if
    it's a retryable provider/infra failure, else ``None``.

    Shared by both providers so the mapping can't drift. Call this only AFTER the
    permanent classifications (401 / 429-quota / 403 model-gate) have been ruled
    out — this decides between "retryable transient" and "generic unavailable".

    ``retry_after`` is the parsed ``Retry-After`` hint (see
    :func:`retry_after_seconds`); it is attached to the velocity-429 result so
    the session waits the interval the server actually named (ENG-1537).

    ``velocity_confirmed`` says the caller POSITIVELY identified a velocity
    limit — our gateway's ``rate_limited`` reason header or body code, or
    Azure's ``retry-after-ms`` header. Only then
    does the 429 earn a session wait. The absence of billing carriers is not
    evidence of transience: both fail-fast guards below are string-exact, so a
    provider whose quota denial uses a different dialect (Gemini sends an
    INTEGER ``code`` with ``status: RESOURCE_EXHAUSTED``) slips past them and
    would otherwise spend the whole budget waiting out a daily quota that resets
    at midnight — then be told it is not a credits problem. Unconfirmed 429s
    keep the pre-ENG-1537 behaviour: typed, honest, and failed fast.
    """
    parsed = ProviderErrorBody.parse(body)
    # Two body dialects: Anthropic nests the error under `error` ({"error":
    # {"type": ...}}); the OpenAI SDK unwraps its envelope (`body.get("error",
    # body)`) so the type sits at the TOP level. Read the nested object when
    # present, otherwise treat the body itself as the error object — so the
    # mid-stream case classifies on BOTH providers (ENG-673, Sam's review).
    # Unlike the other readers, a present envelope wins outright here: its
    # `type` and `code` are read without falling back to the top level.
    err = parsed.envelope if parsed.has_envelope else parsed.top
    etype = err.type or err.code
    # A mid-stream failure has no real HTTP error status (it's smuggled into an
    # already-sent 200, or there's no status at all), so the SDK never retried it
    # → the session must. A request-time error carries a real 4xx/5xx → the SDK
    # already retried → fail fast.
    session_backoff = status_code is None or status_code == 200
    if isinstance(etype, str) and etype in _TRANSIENT_ERROR_TYPES:
        # Explicit overload/api_error — the body is authoritative (status may be
        # a misleading 200 mid-stream, or a real 529 at request time).
        return TransientProviderError(
            f"{provider or 'The model provider'} is momentarily overloaded.",
            provider=provider, code=etype, session_backoff=session_backoff, model=model,
            status_code=status_code,
        )
    if isinstance(status_code, int) and 500 <= status_code < 600:
        return TransientProviderError(
            f"{provider or 'The model provider'} returned {status_code}.",
            provider=provider, code=f"http_{status_code}", session_backoff=False, model=model,
            status_code=status_code,
        )
    if status_code == 429:
        # Plain rate-limit ("slow down"), NOT an out-of-quota 429. Quota 429s are
        # mapped upstream (OpenAI's carries ``insufficient_quota``, the M3 gate's
        # allowance and free-serving fuse 429s carry a billing code). A body with
        # only a FastAPI `detail` is a rate limit too: the MindsHub edge answers a
        # request flood with one, and no MindsHub service sends a quota 429 in
        # that shape. The guards here are defense for direct callers, and for a
        # mapper whose origin gate refused the code — a billing failure is
        # permanent and must never enter the retry loop (ENG-1169).
        if etype == "insufficient_quota":
            return None
        if wallet_denial_code(body):
            # Deliberately NOT origin-gated (ENG-1693), for a plainer reason
            # than an earlier version of this comment claimed. It said gating
            # would make a hostile wallet code "retryable"; that is false —
            # both this branch and the fallthrough reach the same count-based
            # retry, so retryability is unchanged either way. The real reasons
            # are that this call site cannot see the origin (it receives only
            # status + body, never the exception), and that suppressing a
            # retry is conservative regardless of who sent the code: retrying
            # a third party's quota denial cannot succeed either.
            return None
        # session_backoff=True, unlike every other request-time status here
        # (ENG-1537). The flag means "should the SESSION spend its budget on
        # this?", and the SDK's own 2 retries fire seconds apart — the right
        # answer for a 5xx that recovers instantly, and useless against a
        # per-minute token ceiling. Leaving it False sent this down the
        # count-based path, which re-issued the request TWICE with no delay and
        # a recovery note appended each time: told "too many tokens per
        # minute", we immediately sent more. This is the one failure class
        # where waiting is both necessary and sufficient, so it waits — for the
        # interval the server named, when it named one.
        return _rate_limited(
            provider=provider, model=model, velocity_confirmed=velocity_confirmed,
            retry_after=retry_after, status_code=status_code,
        )
    return None


def raise_on_empty_response(
    *, content: str, tool_calls: list, stop_reason: str | None,
    provider: str = "", model: str = "",
) -> None:
    """Fail loud on an empty 200: no content, no tool calls, no stop reason.

    The non-streaming mirror of the streaming truncated-response guard (ENG-673).
    An empty-from-start 200 is:

    - a weak incident signal (real mid-incident silence surfaces as a dropped
      connection / read timeout, which back off above), and
    - a strong broken/misconfigured-endpoint signal.

    So it fails fast (``session_backoff=False``) rather than looping the retry
    budget — and, critically, raises instead of handing back an empty
    ``LLMResponse`` the agent would misdiagnose as a backend outage.
    """
    # Empty-string stop_reason ("" — no real provider sends it) is treated as
    # absent, same as None: a truthiness check keeps the guard from being fooled.
    if content or tool_calls or stop_reason:
        return
    raise TransientProviderError(
        f"{provider or 'The model provider'} returned an empty response — try again in a moment.",
        provider=provider or "The model provider", code="empty_response",
        session_backoff=False, model=model,
    )


class ModelUnavailableError(ConnectionError):
    """Raised when the gateway rejects the requested model with a structured 403.

    The MindsHub gateway distinguishes two cases via ``error.code``:

    - ``model_access_denied`` — the caller's plan tier doesn't include the
      model (an upgrade fixes it).
    - ``model_disabled`` — an admin kill switch (an upgrade does NOT fix it).

    An org admin's model rule is the subclass :class:`ModelRestrictedError`,
    with code ``model_restricted``.

    Subclasses ConnectionError so call sites that only know the legacy
    ConnectionError mapping keep working unchanged; typed consumers
    (cowork-server's turn-error mapping) read ``code``/``model`` to pick the
    right user-facing remedy instead of string-matching.
    """

    def __init__(self, message: str, *, code: str, model: str) -> None:
        super().__init__(message)
        self.code = code
        self.model = model


# The gateway's deny detail for a 403 that an org admin's model rule caused,
# and the ``code`` that :class:`ModelRestrictedError` carries for it.
_MODEL_RESTRICTED = "model_restricted"


class ModelRestrictedError(ModelUnavailableError):
    """403 with the ``model_restricted`` deny detail: an org admin restricted the model.

    Only :func:`mindshub_model_restriction` raises it. Credits do not lift it,
    so its copy carries no billing link, and the remedy is choosing another
    model. A 403 ``permission_denied`` without the deny detail is not this
    error: it stays the generic ConnectionError.

    Subclassing ``ModelUnavailableError`` keeps every existing catch working:
    the no-retry re-raise in ``ChatSession.turn_stream`` and the verifier's
    ``_DENIED_VERDICT_ERRORS`` latch (both ``anton/core/session.py``), and
    ``_default_turn_error_action`` in ``anton/chat.py``. The class NAME is what
    survives a hosted turn: ``cloud_turn.__main__._scrub`` sends only
    ``"TypeName: message"``.
    """

    def __init__(self, message: str, *, model: str) -> None:
        super().__init__(message, code=_MODEL_RESTRICTED, model=model)


# The gateway's deny detail when zero data retention rules the model out.
_ZDR_RESTRICTED = "zdr_restricted"


class ZdrRestrictedError(ModelUnavailableError):
    """403 with the ``zdr_restricted`` deny detail: the org's zero data retention rules the model out.

    Raised beside :class:`ModelRestrictedError` and for the same reasons; its
    class NAME is what a hosted turn's ``_scrub`` carries to cowork-server.
    """

    def __init__(self, message: str, *, model: str) -> None:
        super().__init__(message, code=_ZDR_RESTRICTED, model=model)


# The gateway's deny detail for a key whose owner may only view its workspace.
_WORKSPACE_READ_ONLY = "workspace_read_only"


class WorkspaceReadOnlyError(ConnectionError):
    """403 with the ``workspace_read_only`` deny detail: the key's owner may only view its workspace.

    Not a model problem, so not a :class:`ModelUnavailableError`, and not a bad credential, so not
    a :class:`ProviderAuthError`. With no shared base, it is listed by name wherever a permanent
    refusal must not be retried: the turn loop, the verifier's denied set and the CLI's default action.
    Its class NAME is what a hosted turn's ``_scrub`` carries to cowork-server.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.code = _WORKSPACE_READ_ONLY


class ContentValidationError(ConnectionError):
    """Raised when the provider permanently rejects a request over content
    already in conversation history — a schema/shape mismatch (e.g. an image
    block built for the wrong provider), not a provider-availability issue.

    Also the BASE of ``ContentTooLargeError`` (ENG-2689), so callers that want
    "the provider permanently refused our content, repair the history and stop
    retrying" should keep testing against THIS type; only callers choosing
    user-facing copy need to distinguish the subtype, because the remedies
    differ. Raise the subclass, catch the parent.

    Distinct from every other permanent-failure type here in one way that
    matters: retrying the IDENTICAL request fails identically every time,
    because the translation that produced the bad block runs fresh from
    valid stored history on every call — the request never changes between
    attempts, so "try again" (the generic ConnectionError copy) is actively
    wrong (ENG-1992). cowork-server's turn-error mapping detects this type
    (or its scrubbed class name, on the remote/pod path — see
    ``cloud_turn._scrub``) and both surfaces honest copy AND repairs the
    offending content in the conversation's stored history, so the next turn
    doesn't resend the same poison.

    Subclasses ConnectionError so call sites that only know the legacy
    ConnectionError mapping keep working unchanged.
    """

    def __init__(self, message: str, *, code: str = "content_validation") -> None:
        super().__init__(message)
        self.code = code


class ContentTooLargeError(ContentValidationError):
    """The provider permanently refused the request because content already in
    history is too BIG for it — an image whose pixel dimensions or byte size
    exceed what the model accepts (ENG-2689) — rather than the wrong SHAPE.

    Split from its parent for one reason: the remedy differs, and only the user
    can apply it. A shape mismatch is our own serialization bug, repaired
    server-side, and "we fixed it, keep going" is honest copy. A size refusal
    gets the same repair (the offending image is stripped so the conversation
    is not stuck re-sending it forever), but the user still has to attach
    something smaller — so telling them it is fixed and they can carry on is
    not true. Hence a distinct type, and downstream, a distinct card.

    Subclasses ContentValidationError so every existing caller keeps behaving
    correctly without knowing the subtype exists: the session's no-retry rule
    and cowork-server's history repair both key on the parent.

    The class NAME is load-bearing. A remote/pod turn crosses the wire as
    ``"<ExceptionType>: <message>"`` (``anton.cloud_turn.__main__._scrub``), so
    on the hosted path the type name is the ONLY discriminator the host
    receives — the ``code`` attribute does not survive the trip.
    """

    def __init__(self, message: str, *, code: str = "content_too_large") -> None:
        super().__init__(message, code=code)


class RequestRefusedError(Exception):
    """The provider refused the request itself, so the identical request fails
    identically every time: a setting the model does not accept (function tools
    with a reasoning effort on chat.completions, or an effort value it does not
    know), or a prompt its policy blocks (``content_filter`` or
    ``invalid_prompt``, as a 400 or as an in-band Responses failure).

    A re-send is rebuilt from the same settings and history, so it fails the
    same way. The session's explain-the-failure call after the re-sends sends
    no tools. For a refused effort it can pass, and its prose then ends the
    turn as the answer. For a blocked prompt it is refused too, and the raw
    provider error ends the turn as prose. Either way the host shows no error.
    So the session ends the turn on the first refusal, and the host shows this
    one.

    ``code`` names the refusal: ``parameter_refused`` for a refused setting, or
    the provider's own code for a refused prompt. ``status_code`` is the HTTP
    status it was classified from, and ``None`` for a failure inside a 200
    stream.

    Not a ``ConnectionError``, unlike most types here: callers read that base
    as a failure a retry may fix (the verifier counts it as transient), and a
    retry cannot fix this one. The class NAME is what survives a hosted turn
    (``cloud_turn.__main__._scrub``).
    """

    def __init__(self, message: str, *, code: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def _describe_seconds(*, seconds: float) -> str:
    if seconds >= 60 and seconds % 60 == 0:
        minutes = int(seconds // 60)
        return f"{minutes} minute" if minutes == 1 else f"{minutes} minutes"
    if seconds == int(seconds):
        whole = int(seconds)
        return f"{whole} second" if whole == 1 else f"{whole} seconds"
    return f"{seconds:g} seconds"


class ModelCallTimeoutError(Exception):
    """A model call sent no output for its whole idle deadline, so
    ``LLMClient`` stopped it.

    The deadline restarts with every event the provider sends and runs across
    the SDK's own retries, so a model that is slow but writing is never cut.
    The turn ends on the first one with no auto-retry: a provider that stayed
    silent for the whole deadline would make a re-send wait it out again.

    A plain ``Exception``, not a ``ConnectionError``: callers read that base as
    a network blip a retry may fix (the verifier's transient catch, the
    generate_artifact stream-drop retry), and this one is not.

    ``code`` is the wire code the host maps to its card. The class NAME is what
    survives a hosted turn (``cloud_turn.__main__._scrub``).
    """

    code = "model_timeout"

    def __init__(
        self,
        message: str | None = None,
        *,
        role: str = "",
        model: str = "",
        idle_timeout_s: float | None = None,
    ) -> None:
        if message is None:
            waited = (
                _describe_seconds(seconds=idle_timeout_s)
                if idle_timeout_s is not None
                else "too long"
            )
            message = f"The model sent no output for {waited}, so the call was stopped."
        super().__init__(message)
        self.role = role
        self.model = model
        self.idle_timeout_s = idle_timeout_s


# Phrases that identify a permanent, content-SHAPED rejection (ENG-1992) in the
# two dialects we have actually observed. Matched on the provider's prose
# because no provider gives this a structured code.
_CONTENT_SHAPE_PHRASES = (
    "supported values are",
    "does not match any of the expected tags",
)

# The shape phrases above are generic enum-validation prose: a provider emits
# "Supported values are: ..." for ANY bad enum, `reasoning_effort` and
# `tool_choice` included. On their own they are not evidence that the rejected
# thing was CONTENT — and acting on them is destructive, because downstream a
# content rejection strips every image block from the conversation's stored
# history. A `reasoning_effort` typo must not cost the user their images while
# leaving the real configuration error unfixed (review of #484).
#
# So a phrase must be corroborated: either the `param` points into a content
# array, or the message names a content-block type. Quoted matching, because
# these dialects quote the offending and permitted tags — and an unquoted
# provider simply falls through to the old generic handling, which is the safe
# direction to be wrong in.
_CONTENT_BLOCK_TOKENS = (
    "image", "image_url", "input_image", "input_file", "input_audio",
    "input_text", "output_text", "refusal", "tool_use", "tool_result",
    "document", "computer_screenshot",
)


def _names_a_content_block(message_low: str) -> bool:
    return any(
        f"'{tok}'" in message_low or f'"{tok}"' in message_low
        for tok in _CONTENT_BLOCK_TOKENS
    )

# ...and a content-SIZE rejection (ENG-2689). Observed live as OpenAI's
# "requires 32400 patches after processing, exceeding the limit of 30000.
# Please resize the image and try again"; Anthropic phrases the same refusal as
# "image dimensions exceed max allowed size" / "image exceeds N MB maximum".
_CONTENT_SIZE_PHRASES = ("resize", "too large", "exceed", "dimension")

# Cap on how much provider prose is quoted back to the user. Long enough for
# the observed sentence and its remedy, short enough that a provider echoing a
# chunk of the request can't turn an error card into a wall of text.
_MAX_PROVIDER_DETAIL_CHARS = 300


def _quote_provider(message: str) -> str:
    """Credential-scrubbed, whitespace-collapsed, length-capped provider prose,
    safe to show a user. Scrubbed because some dialects echo request content
    back inside the error message, and this string ends up on screen."""
    from anton.utils.datasources import scrub_credentials

    detail = " ".join(scrub_credentials(message).split())
    if len(detail) > _MAX_PROVIDER_DETAIL_CHARS:
        detail = detail[: _MAX_PROVIDER_DETAIL_CHARS - 1].rstrip() + "\u2026"
    return detail


def _provider_said(message: object) -> str:
    """`` The provider said: <quote>`` to append to curated copy, or ``""``
    when the provider sent no message to quote."""
    if not isinstance(message, str) or not message.strip():
        return ""
    return f" The provider said: {_quote_provider(message)}"


def _image_too_large(message: object) -> ContentTooLargeError:
    """The size refusal, shared by the 400 classifier and the Responses one."""
    return ContentTooLargeError(
        "An image in this conversation is too large for the model to "
        f"accept.{_provider_said(message)} "
        "That image will be removed automatically so the conversation can "
        "continue \u2014 re-attach a smaller or lower-resolution copy if you "
        "still need it."
    )


def _content_rejected(*, code: str = "content_validation") -> ContentValidationError:
    """The shape refusal, shared by the 400 classifier and the Responses one.

    The Responses one passes the provider's image code, which names the one
    image it could not use (`is_image_refusal` reads it).
    """
    return ContentValidationError(
        "The model provider rejected part of this conversation's content "
        "(an attachment or image in an unsupported format). That content "
        "will be removed automatically so the conversation can continue.",
        code=code,
    )


def _prompt_refused(
    message: object, *, code: str, status_code: int | None,
) -> RequestRefusedError:
    """The prompt refusal, shared by the 400 classifier and the Responses one."""
    return RequestRefusedError(
        "The model provider refused this conversation's prompt, so sending it "
        f"again would fail the same way.{_provider_said(message)} Change the "
        "request. If the refused content is earlier in the conversation, "
        "start a new one.",
        code=code,
        status_code=status_code,
    )


def classify_content_rejection(
    *, error_type: str | None, message: str | None, param: str | None = None,
) -> "ContentValidationError | None":
    """Classify a 400 that blames the request's OWN content, else None.

    Shared by the OpenAI-compatible and Anthropic status-error mappers for the
    same reason ``classify_404`` is (ENG-1139): the heuristic and its exact
    wording must not drift between providers. Before ENG-2689 only the OpenAI
    mapper had this branch at all, so a BYOK-Anthropic user hit the identical
    bug with none of the handling.

    Two families, both permanent, both meaning "retrying the identical request
    fails identically forever":

    * **shape** (ENG-1992) — a content block reached the provider in a form it
      cannot parse. Our bug; repaired server-side; nothing for the user to do.
    * **size** (ENG-2689) — an image exceeds the provider's pixel or byte
      limit. Not our bug; repaired the same way so the conversation survives,
      but the user must re-attach something smaller.

    Size is tested FIRST as a tie-break, not because anything observed needs
    it: neither live body satisfies both tests today (the OpenAI patch-limit
    400 carries ``param="input"``, and Anthropic's dimension refusal puts its
    content path in the MESSAGE, not the param — checked, both miss the shape
    predicate). It is ordered anyway because a body that ever satisfies both
    is far more likely to be a size refusal carrying a content-indexed param
    than a shape refusal that talks about resizing, and the size copy names a
    concrete limit and remedy where the shape copy can only say "unsupported
    format". Settling the tie-break now costs one line; discovering it later
    costs another user.

    Over-matching here is not free: downstream this triggers stripping EVERY
    image block from the conversation's stored history. So the size family
    additionally requires the provider to have mentioned an image at all — a
    400 about, say, a too-long text field must never cost the user their
    images. Deliberately conservative: an unrecognised 400 keeps its old
    behaviour rather than risking a destructive false positive.
    """
    if (error_type or "").strip().lower() != "invalid_request_error":
        return None

    raw = message or ""
    low = raw.lower()
    par = (param or "").lower()

    if "image" in low and any(phrase in low for phrase in _CONTENT_SIZE_PHRASES):
        return _image_too_large(raw)

    # A param pointing into a content array is evidence on its own.
    _content_param = ".content[" in par or par.endswith(".content")
    # Otherwise the phrase needs the message to name a content-block type AND
    # the provider not to have pointed at some other field. Both live dialects
    # satisfy that: the OpenAI one carries a content-indexed `param`, the
    # Anthropic one carries no `param` at all. A param that is present and is
    # NOT a content path is positive evidence the rejected thing was not
    # content — `modalities` legitimately takes the value 'image', so
    # "Supported values are: 'image', 'audio'" for a bad `modalities` would
    # otherwise still reach the repair that deletes the user's images.
    _corroborated_phrase = (
        not par
        and any(phrase in low for phrase in _CONTENT_SHAPE_PHRASES)
        and _names_a_content_block(low)
    )
    if _content_param or _corroborated_phrase:
        return _content_rejected()

    return None


# Words a provider's refusal of an image part uses: OpenAI names the part
# ("image_url is only supported by certain models"), and servers for
# text-only models name what the model lacks ("not a multimodal model").
_IMAGE_REFUSAL_WORDS = ("image", "vision", "multimodal", "multi-modal")


def is_image_refusal(exc: BaseException) -> bool:
    """Whether the provider may have refused a request for carrying image
    parts at all, as it does when the model takes no image input.

    True for the shape rejection ``classify_content_rejection`` raises (a
    ``ContentValidationError`` with its default code), and for a 400 or 422
    whose error names an image. The second is how an OpenAI-compatible API
    refuses an image sent to a model that takes no image input: OpenAI
    answers chat.completions with "Invalid content type. image_url is only
    supported by certain models." ``classify_content_rejection`` leaves that
    400 unnamed on purpose, because its remedy removes every image in the
    conversation.

    False for a refusal of one image, which says nothing about images in
    general: ``ContentTooLargeError`` (an image over the provider's size
    limit), and a Responses API image code (``classify_responses_failure``
    keeps it on the error), on the error or in a 400's body. False for a
    ``TransientProviderError`` too, which is a provider fault whatever its
    text mentions.

    Only "may have": a 400 that merely mentions an image passes. So the
    caller removes only images it added itself, and treats the refusal as
    theirs only once the request goes through without them.
    """
    if isinstance(exc, (ContentTooLargeError, TransientProviderError)):
        return False
    if isinstance(exc, ContentValidationError):
        return exc.code not in _RESPONSES_IMAGE_CODES
    if getattr(exc, "status_code", None) not in (400, 422):
        return False
    if ProviderErrorBody.parse(getattr(exc, "body", None)).code in _RESPONSES_IMAGE_CODES:
        return False
    text = f"{exc} {getattr(exc, 'body', '')}".lower()
    return any(word in text for word in _IMAGE_REFUSAL_WORDS)


# The sentence OpenAI and Azure send when chat.completions refuses function
# tools for a model that reasons by default, whether or not the request set an
# effort. Azure documents only this sentence, not the body's `param`.
_TOOLS_WITH_EFFORT_REFUSAL = "function tools with reasoning_effort are not supported"

# Codes that name a prompt the provider's policy blocks: Azure's prompt filter
# (`content_filter`) and OpenAI's flagged prompt (`invalid_prompt`), sent as a
# request-time 400 or as an in-band Responses failure. A filtered OUTPUT is
# documented to end `incomplete` instead, so it stays a stop reason: an answer
# that stops early, with no error. That is not yet observed on Azure. If Azure
# ever fails a filtered output in-band with `content_filter`, the turn shows
# this error instead.
_PROMPT_REFUSAL_CODES = ("content_filter", "invalid_prompt")


def classify_request_refusal(
    *, status_code: int, code: object, message: object, param: object,
) -> RequestRefusedError | None:
    """Classify a 400 that refuses the request outright, else None.

    Two refusals qualify. A refused reasoning effort: ``param`` naming
    ``reasoning_effort`` (which also covers an effort value the model does not
    accept), or the tools-with-effort sentence, for a body that names no param.
    A blocked prompt: ``code`` in ``_PROMPT_REFUSAL_CODES``. Azure's prompt
    filter sends no ``type``, so no rule keyed on ``invalid_request_error``
    sees it.

    Narrow on purpose. Every other 400 keeps the session's retry-then-explain
    path, and a history-shape 400 needs it: an orphan tool call can heal on the
    re-send once the session seals it. The caller runs this after the
    context-overflow and content classifiers, so a body that also matches one of
    those keeps its recovery.
    """
    if status_code != 400:
        return None
    names_the_refusal = (
        isinstance(message, str) and _TOOLS_WITH_EFFORT_REFUSAL in message.lower()
    )
    if param == "reasoning_effort" or names_the_refusal:
        return RequestRefusedError(
            "The model provider refused this request's reasoning effort, so sending "
            f"it again would fail the same way.{_provider_said(message)} Change the "
            "model or its reasoning effort in the model settings.",
            code="parameter_refused",
            status_code=status_code,
        )
    if isinstance(code, str) and code in _PROMPT_REFUSAL_CODES:
        return _prompt_refused(message, code=code, status_code=status_code)
    return None


# In-band Responses API image codes, by the recovery each one gets. Every
# image code is about an image already in the history, so each gets the history
# repair; the size codes also ask the user for a smaller copy.
_RESPONSES_IMAGE_TOO_LARGE_CODES = ("image_too_large", "image_file_too_large")
_RESPONSES_IMAGE_REJECTED_CODES = (
    "invalid_image", "invalid_image_format", "invalid_base64_image",
    "invalid_image_url", "invalid_image_mode", "image_too_small",
    "image_parse_error", "image_content_policy_violation",
    "unsupported_image_media_type", "empty_image_file",
    "failed_to_download_image", "image_file_not_found",
)
# Each names one image the provider could not use (`is_image_refusal`).
_RESPONSES_IMAGE_CODES = _RESPONSES_IMAGE_TOO_LARGE_CODES + _RESPONSES_IMAGE_REJECTED_CODES


def classify_responses_failure(
    body: object, *, provider: str, model: str,
) -> ContextOverflowError | TransientProviderError | RequestRefusedError | ContentValidationError | None:
    """The typed error for an in-band Responses API failure that names its
    cause, else None.

    In-band means a ``response.failed`` event, a stream ``error`` event, or a
    non-streamed response with status ``failed``: all arrive inside a 200. Each
    named code gets the typed error for its cause, so the session runs that
    cause's handling: compaction for an overflow, the session wait for a
    rate limit, the history repair for an image, and a visible error for a
    refused prompt. ``None`` leaves any other code to the caller's transient
    handling.

    A rate limit gets the session wait. Its code names a rate limit, quotas and
    spend caps have their own codes, and with no hint the wait runs the backoff
    curve inside the rate-limit budget.
    """
    parsed = ProviderErrorBody.parse(body)
    code = parsed.code
    if not isinstance(code, str):
        return None
    message = parsed.top.message or parsed.envelope.message
    if code == "context_length_exceeded":
        return ContextOverflowError(message if isinstance(message, str) else code)
    if code == "rate_limit_exceeded":
        return _rate_limited(
            provider=provider, model=model, velocity_confirmed=True,
            retry_after=None, status_code=None,
        )
    if code in _PROMPT_REFUSAL_CODES:
        return _prompt_refused(message, code=code, status_code=None)
    if code in _RESPONSES_IMAGE_TOO_LARGE_CODES:
        return _image_too_large(message)
    if code in _RESPONSES_IMAGE_REJECTED_CODES:
        return _content_rejected(code=code)
    return None


def classify_404(
    model: str,
    *,
    message: str | None,
    code: str | None = None,
    status: str | None = None,
    error_type: str | None = None,
) -> "ModelUnavailableError | EndpointConfigurationError":
    """Classify a bare 404 as model-not-found vs. endpoint-misconfiguration.

    Shared by the OpenAI-compatible and Anthropic status-error mappers
    (ENG-1139) so the heuristic — and the exact non-duplicated wording —
    can't drift between them. A bare 404 does NOT by itself mean the model
    is missing: a wrong base URL, a missing ``/v1``, a reverse-proxy route,
    or an unsupported API path all 404 too, and there "switch models" is
    the wrong remedy (ENG-1145). Only treat it as model-not-found when the
    structured body actually points at the model: OpenAI's
    ``code="model_not_found"``, Anthropic's ``error.type="not_found_error"``,
    or a model-oriented message (Gemini's ``status="NOT_FOUND"`` with
    "models/<id> is not found / no longer available"). Everything else is
    surfaced as an endpoint/configuration failure carrying the provider's
    own words.
    """
    msg_l = message.lower() if isinstance(message, str) else ""
    status_str = (status or "").upper()
    model_specific = (
        code == "model_not_found"
        or error_type == "not_found_error"
        or (
            "model" in msg_l
            and (
                status_str == "NOT_FOUND"
                or "not found" in msg_l
                or "not available" in msg_l
                or "no longer available" in msg_l
                or "does not exist" in msg_l
            )
        )
    )
    # Provider message as a leading-space fragment with a normalized
    # terminator, so the appended copy reads cleanly whether or not the
    # provider punctuated its own message (Gemini's ends in a period; a raw
    # proxy/FastAPI detail may not).
    clean = message.strip() if isinstance(message, str) else ""
    if clean and clean[-1] not in ".!?":
        clean += "."
    suffix = f" {clean}" if clean else ""
    if model_specific:
        reason = f":{suffix}" if suffix else "."
        return ModelUnavailableError(
            f"The model '{model}' isn't available{reason} Switch models in Settings.",
            code="model_not_found", model=model,
        )
    # Not model-specific → almost always a misrouted/misconfigured endpoint
    # (bad base URL, missing /v1, proxy route). Permanent for this request,
    # but the remedy is the endpoint config, not the model — a distinct type
    # so the CLI defaults it to `setup` (fix provider/endpoint), not `retry`,
    # and never to "switch models" (ENG-1145 review).
    return EndpointConfigurationError(
        f"The model endpoint returned 404 — check the endpoint URL and model "
        f"configuration.{suffix}"
    )


def classify_markup_bad_request(body: object) -> "EndpointConfigurationError | None":
    """Classify a 400 whose body is HTML or XML as a misrouted request.

    Shared by the OpenAI-compatible and Anthropic 400 paths. Both SDKs keep a
    body that is not JSON as the raw string, and use that string as the
    exception's message too. A model API answers in JSON, so markup means the
    request reached some other service, such as a web server, a proxy, a CDN
    or a storage bucket.

    The 400 path is the one that needs this. Its unclassified errors re-raise
    the SDK error, raw body included. Other statuses go through
    ``_raise_for_status_error``, which always ends in anton's own copy.

    The identical request fails identically on a retry, and the raw body is
    neither safe nor useful to show. So this returns curated copy that leaves
    the body out, and the session fails the turn at once instead of spending
    its retries. Returns None for any other body, so JSON 400s keep their
    existing handling.
    """
    if not (isinstance(body, str) and body.lstrip().startswith("<")):
        return None
    return EndpointConfigurationError(
        "The model endpoint returned 400 with a web page or other non-API "
        "response, so the request likely reached the wrong service — check "
        "the endpoint URL configuration."
    )


class EndpointConfigurationError(ConnectionError):
    """Raised when a request fails in a way that points at the endpoint
    configuration — a wrong base URL, a missing ``/v1``, a reverse-proxy route,
    or an unsupported API path — rather than at the model or a transient outage.

    Permanent for the identical request (a retry re-sends it to the same broken
    route), and the remedy is the provider *setup* flow (fix the base URL /
    route), NOT switching models and NOT waiting. Subclasses ConnectionError so
    legacy call sites that only know the ConnectionError mapping keep working;
    the interactive CLI reads the type to default such a failure to ``setup``
    rather than ``retry`` (ENG-1145 review).
    """


# --------------------------------------------------------------------------- #
# Curated failures + the analytics vocabulary for them (ENG-1361)
# --------------------------------------------------------------------------- #

# Every CURATED failure: a typed exception carrying user-ready copy that a host
# maps to an actionable card. These must FAIL a turn, never be wrapped into
# assistant prose — the card can only fire when the exception propagates, and
# the generic "please try again or rephrase your request" fallback is actively
# wrong for all of them (rephrasing cannot fix an outage, a dead credential, or
# an empty wallet).
#
# Listed HERE, beside the class definitions, rather than at the consumer in
# `session.py`: the previous allowlist lived next to the `except` that used it,
# and drifted three times — each omission found by a user hitting it in
# production rather than by the suite (ENG-1361, ENG-1310). Adding a class now
# means ignoring the comment directly above it, and `test_curated_errors.py`
# fails on any exception class defined in this module that is neither listed
# here nor deliberately excluded.
#
# NOT a marker base class on purpose: a mixin would change the MRO of every one
# of these across a version-skew boundary that cowork-server already handles
# defensively (it imports each type lazily precisely because anton's version
# floats underneath it). High risk, and the module-walk test gives the same
# guarantee without touching the hierarchy.
#
# Builtin `ConnectionError` is deliberately ABSENT even though the status
# mapper's terminal catch-all raises one: it is the base class of half this
# tuple and of unrelated socket failures, so listing it would silently curate
# everything. Giving that catch-all its own type is ENG-1283.
CURATED_PROVIDER_ERRORS: tuple[type[BaseException], ...] = (
    ContextOverflowError,
    TokenLimitExceeded,
    # Subclasses of TokenLimitExceeded, listed for the same reason as
    # ContentTooLargeError below. The base is never raised on its own.
    MindsHubBillingStop,
    WalletEmptyError,
    AllowanceExhaustedError,
    WindowAllowanceExhaustedError,
    ModelNotInTierError,
    FreeServingPausedError,
    BudgetExceededError,
    ProviderAuthError,
    StructuredOutputError,
    TransientProviderError,
    ProviderOverloadedError,
    ModelUnavailableError,
    # Subclass of ModelUnavailableError, listed by name for the same reason as
    # ContentTooLargeError below.
    ModelRestrictedError,
    ZdrRestrictedError,
    WorkspaceReadOnlyError,
    ContentValidationError,
    # Subclass of ContentValidationError, so isinstance() already covered
    # it — listed anyway because the triage test compares NAMES, which is
    # what makes a new type fail at authoring time rather than in prod.
    ContentTooLargeError,
    EndpointConfigurationError,
    RequestRefusedError,
    ModelCallTimeoutError,
)


def _exception_chain(*, exc: BaseException) -> Iterator[BaseException]:
    """Yield `exc`, then its cause, its context and its group members, depth first.

    Each exception is yielded once, so a cycle ends the walk. `__context__` is
    followed even when `__suppress_context__` is set: a wrapper raised
    `from None` can still repeat the provider error's text in its own message.
    """
    pending = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        # Pushed in reverse so the walk pops the cause first and the members last.
        if isinstance(current, BaseExceptionGroup):
            pending.extend(reversed(current.exceptions))
        if current.__context__ is not None:
            pending.append(current.__context__)
        if current.__cause__ is not None:
            pending.append(current.__cause__)


def _provider_error(*, exc: BaseException) -> BaseException | None:
    """The first provider error in `exc`'s chain, found by type alone."""
    from anthropic import AnthropicError
    from openai import OpenAIError

    provider_types = (OpenAIError, AnthropicError, *CURATED_PROVIDER_ERRORS)
    return next((error for error in _exception_chain(exc=exc) if isinstance(error, provider_types)), None)


class ProviderErrorFilter(logging.Filter):
    """Keep provider diagnostics while omitting exception bodies and cause traces.

    SDK errors can echo prompts, tool arguments and credentials. Typed errors
    retain those SDK errors as causes, so logging their traceback would undo
    the adapters' safe warnings. Filter only records holding a provider error;
    callers' propagated exceptions and unrelated tracebacks stay unchanged.

    The replacement names the record's own exception class, the provider
    error's class and the provider error's own HTTP status. Class names come
    from code, and a status is logged only when it is a real HTTP status code.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        candidates: list[BaseException] = []
        if record.exc_info and record.exc_info[1] is not None:
            candidates.append(record.exc_info[1])
        if isinstance(record.msg, BaseException):
            candidates.append(record.msg)
        args = record.args.values() if isinstance(record.args, dict) else (record.args or ())
        candidates.extend(arg for arg in args if isinstance(arg, BaseException))
        for exc in candidates:
            provider_error = _provider_error(exc=exc)
            if provider_error is None:
                continue
            record._diagnostic_safe_template = True
            record.error_type = type(exc).__name__
            record.provider_error = type(provider_error).__name__
            record.status_code = _log_status(status=getattr(provider_error, "status_code", None))
            record.msg = "Provider operation failed: error_type=%s provider_error=%s status=%s"
            record.args = (
                type(exc).__name__, type(provider_error).__name__,
                _log_status(status=getattr(provider_error, "status_code", None)),
            )
            record.message = record.getMessage()
            record.exc_info = None
            record.exc_text = None
            record.stack_info = None
            break
        return True


# The analytics vocabulary for WHY the provider failed, kept deliberately small
# and closed (ENG-1361). `code` on the exception cannot serve this purpose: it
# selects the client's error card (`provider_overloaded` / `rate_limited` are
# matched literally in ChatView.jsx), so it is a wire contract with the
# renderer, not a free label. And the raw codes mix cardinalities — `http_503`
# next to `connection_error` — which would spread one failure mode across many
# analytics rows. The HTTP status, when there is one, rides in its own field.
PROVIDER_FAILURE_KINDS: frozenset[str] = frozenset({
    "overload_signal",     # the provider SAID it was overloaded / erroring
    "rate_limit",          # velocity 429 — waiting is the remedy
    "http_5xx",            # request-time 5xx status
    "connection_failure",  # never reached it, or the connection dropped
    "bad_response",        # a 200 whose body was unusable
    "no_output",           # the call sent nothing for its whole idle deadline
})

# Codes that mean "we got a 200 and the body was unusable": an unclassifiable
# mid-stream error event, a stream that stopped early, or one that never
# started. Distinct from `overload_signal` because the provider told us
# nothing about why — claiming overload here would over-report incidents.
_BAD_RESPONSE_CODES = frozenset({
    "stream_error", "truncated_stream", "empty_response", "response_failed",
})


def provider_failure_kind(code: str | None) -> str:
    """Map a `TransientProviderError.code` to `PROVIDER_FAILURE_KINDS`.

    Returns "" for anything unrecognised rather than guessing — an empty value
    in analytics is a prompt to extend the vocabulary, whereas a wrong one is
    invisible. Every code anton currently mints is covered; the exhaustiveness
    check lives in `test_curated_errors.py`.
    """
    if not code:
        return ""
    if code in _TRANSIENT_ERROR_TYPES:
        return "overload_signal"
    if code in _BAD_RESPONSE_CODES:
        return "bad_response"
    if code == "rate_limited":
        return "rate_limit"
    if code == "connection_error":
        return "connection_failure"
    if code == ModelCallTimeoutError.code:
        return "no_output"
    if code.startswith("http_"):
        # Only 5xx is minted with this prefix (`classify_transient`), and the
        # pattern accepts only that exact shape: a future 4xx maps to "" rather
        # than to a server fault, which is the one direction that misleads an
        # operator.
        return "http_5xx" if _MINTED_HTTP_CODE.fullmatch(code) else ""
    return ""


@dataclass
class ProviderConnectionInfo:
    """Serializable provider connection details.

    `api_key` is marked repr=False to reduce accidental leakage via logs/debugging.
    """

    provider: str
    api_key: str | None = field(default=None, repr=False)
    base_url: str | None = None
    ssl_verify: bool | None = None
    api_version: str | None = None  # Azure api-version query param
    # The OpenAI transport the provider sends on (an OpenAIProvider.FLAVOR_*),
    # so a pad's model calls use the same API as the agent's. None for others.
    flavor: str | None = None


def call_effort(passed: str | None, own: str | None) -> str | None:
    """The reasoning effort a call sends: the one it passed, else the provider's own.

    An empty one sends none at all, the provider's own included. That is how a
    model route with no effort of its own clears the role's (`model_route`
    in client.py).
    """
    if passed is None:
        return own
    return passed or None


class LLMProvider(ABC):

    async def aclose(self) -> None:
        """Release transport resources. No-op unless the provider holds a client."""
        return None
    # Human-readable provider id (e.g. "anthropic", "openai-compatible").
    name: str = ""
    # Role reported for a call made on this provider outside LLMClient, such
    # as cowork-server's route gate. LLMClient sets it.
    trace_role: str | None = None
    # Receives each call's usage record instead of the log. A scratchpad sets
    # it to send the record to its host.
    usage_sink: Callable[[dict], None] | None = None

    # A host using an OpenAI-compatible transport for another vendor sets
    # the payer's identity at construction (for example, "gemini").
    usage_provider: str | None = None

    def log_usage(
        self, *, model: str, usage: Usage, served_model: str | None, diagnostic: bool = True,
    ) -> None:
        """Report one call's usage to `usage_sink`, or log it when `ANTON_USAGE_LOG` is on.

        Called where the usage is first known, before any check on the reply
        can raise, so a billed call that then fails is still counted.
        """
        role = get_call_role() or self.trace_role
        if current_usage_observer() is not None:
            provider = self.usage_provider or self.name
            if usage.attempt_id is None:
                usage.attempt_id = new_attempt_id()
            if usage.request_id is None:
                usage.request_id = local_request_id()
            emit_usage(ProviderUsageRecord(
                model=model, served_model=served_model, role=usage_role(role), provider=provider,
                agent_id=artifact_agent_id(role), attempt_id=usage.attempt_id,
                request_id=usage.request_id, status="ok" if usage.final_usage else "error",
                timestamp=usage.timestamp or datetime.now(timezone.utc), latency_ms=usage.latency_ms,
                gateway_session_id=usage.gateway_session_id,
                input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                cache_read_tokens=usage.cache_read_tokens, cache_creation_tokens=usage.cache_creation_tokens,
                image_input_tokens=usage.image_input_tokens, image_output_tokens=usage.image_output_tokens,
                reasoning_tokens=usage.reasoning_tokens, web_search_requests=usage.web_search_requests,
            ))
        if not diagnostic or (self.usage_sink is None and not usage_log_enabled()):
            return
        record = _usage_record(
            role=role, model=model, served_model=served_model,
            input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
            cache_read=usage.cache_read_tokens, cache_creation=usage.cache_creation_tokens,
            image_input=usage.image_input_tokens, image_output=usage.image_output_tokens,
        )
        if self.usage_sink is not None:
            self.usage_sink(record)
        else:
            log_usage_record(record)

    @property
    def reasoning_effort(self) -> str | None:
        """The effort this provider sends when a call does not override it."""
        return getattr(self, "_reasoning_effort", None)

    @property
    def accepts_large_output(self) -> bool:
        """Whether the endpoint is known to take output budgets up to 64k tokens.

        Known means Anthropic, the Responses API or the MindsHub gateway. The
        Responses API flavor is also what a host picks for a custom endpoint it
        configured to speak that API, which in practice is OpenAI or Azure.
        False for unknown servers: an OpenAI-compatible server with a small
        context window rejects ``prompt + max_tokens`` above its limit.
        """
        return False

    @property
    def supports_streamed_summarize(self) -> bool:
        """Whether ``stream()`` performs genuine incremental streaming and
        should be used by ``LLMClient.summarize`` to avoid gateway
        non-streaming assembly timeouts on large compaction prompts.
        """
        return False

    def native_web_tools(self) -> set[str]:
        """Subset of {"web_search", "web_fetch"} this provider executes server-side.

        When a tool is declared here, the provider is responsible for translating
        the capability into its own native tool spec (e.g. Anthropic's
        ``web_search_*`` server-tool, OpenAI's Responses API ``web_search``,
        mdb.ai's ``{"type": "web_search"}`` passthrough). Server-side execution
        means the model's response already incorporates the search/fetch
        results — Anton's tool-dispatch loop never sees a ``tool_use`` for
        these names.

        Providers without native support return an empty set, and the session
        falls back to handler-dispatched ``ToolDef``s for any enabled web tools.
        """
        return set()

    def native_search_opens_pages(self) -> bool:
        """Whether this provider's server-side web search can also open pages it is pointed at.

        True where one search tool covers fetch too (OpenAI's Responses ``web_search``): offering
        search there offers fetch, so a chat that asks before opening an acting address can't use it.
        """
        return False

    @abstractmethod
    async def complete(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: dict | None = None,
        max_tokens: int = 4096,
        native_web_tools: set[str] | None = None,
        reasoning_effort: str | None = None,
    ) -> LLMResponse: ...

    def export_connection_info(self) -> ProviderConnectionInfo:
        """Return provider connection details for other runtimes (e.g. scratchpad).

        Providers should override this to expose the minimal needed configuration
        without relying on SDK client internals.
        """
        return ProviderConnectionInfo(provider=self.name)

    async def stream(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int = 4096,
        native_web_tools: set[str] | None = None,
        reasoning_effort: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Stream LLM responses. Default falls back to complete()."""
        # Passed only when set: a subclass written before the parameter existed
        # still works for every call that does not override the effort.
        extra = {"reasoning_effort": reasoning_effort} if reasoning_effort is not None else {}
        response = await self.complete(
            model=model,
            system=system,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
            native_web_tools=native_web_tools,
            **extra,
        )
        if response.content:
            yield StreamTextDelta(text=response.content)
        yield StreamComplete(response=response)
