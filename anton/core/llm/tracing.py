"""Per-turn trace identity for outbound LLM telemetry.

`ChatSession.turn_stream` sets the active `TraceContext` for the
duration of a turn. The OpenAI provider reads it when talking to
MindsHub and attaches langfuse-style headers so every LLM call (and
any nested tool/scratchpad LLM call made within the same asyncio
task) is attributed to the same session + turn server-side.

A `ContextVar` is used so that nested calls — `_stream_and_handle_tools`,
`generate_object` (structured output), the cerebellum's diff call —
all inherit the same trace automatically without threading kwargs
through every layer. A scratchpad runs in its own process, so it gets
the context with each cell instead (see `CELL_TRACE_MARKER`).

Scope: only consumed by the OpenAI provider when its base URL points
at MindsHub. Other providers (direct Anthropic, raw OpenAI, Azure,
Gemini) ignore the context entirely.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import json
from contextvars import ContextVar, Token
from dataclasses import asdict, dataclass, replace


# WHICH AGENT ran the turn (ENG-1694). The canonical definition, alongside the
# surface vocabulary below — the two are orthogonal and must stay so.
#
#   HARNESS_ANTON   the anton agent. Every first-party caller today: the CLI,
#                   cowork-server (desktop and web), and the cloud pod.
#   HARNESS_HERMES  cowork-server's other harness. Emits no langfuse traces yet
#                   (`hermes_harness/harness.py` accepts trace_tags/metadata and
#                   ignores them), so this value has NO volume — a query showing
#                   100% anton is not evidence hermes is unused.
#
# Until ENG-1694 this field also held "cli" and "cloud", which name *places*.
# One field with two vocabularies could answer neither question: a "cli" trace
# could not say which agent ran, and an "anton" trace could not say where. If a
# value answers "where", it belongs in `surface`; a third question gets a third
# field rather than a third meaning here.
HARNESS_ANTON = "anton"
HARNESS_HERMES = "hermes"
VALID_HARNESSES = frozenset({HARNESS_ANTON, HARNESS_HERMES})


# Where the user was when the turn happened (ENG-1459). This is the CANONICAL
# definition; cowork-server imports these rather than repeating the strings, so
# the field cannot pick up a second vocabulary the way ``harness`` did.
#
# `surface` answers WHERE, `harness` answers WHICH AGENT. They are orthogonal:
# a `web` turn and a `desktop` turn can both run the anton agent, and after
# ENG-1694 `harness` will carry only the agent identity (`anton` / `hermes`).
#
#   SURFACE_DESKTOP  the Electron app
#   SURFACE_WEB      the SaaS build (cowork-server derives it from org tenancy)
#   SURFACE_CLI      anton's own interactive chat
#
# Deliberately NOT a value here: the cloud one-turn-per-pod path. That is an
# *execution mode*, not a place a user sits — cowork is its caller, so one web
# turn could legitimately be both — and folding it in would recreate exactly
# the two-vocabularies-in-one-field problem this pair of fields is undoing.
SURFACE_DESKTOP = "desktop"
SURFACE_WEB = "web"
SURFACE_CLI = "cli"
VALID_SURFACES = frozenset({SURFACE_DESKTOP, SURFACE_WEB, SURFACE_CLI})

# Tags are the only Langfuse dimension a filter can reach cheaply, but they are
# a flat namespace shared with caller-supplied tags — so the value is prefixed.
# Two reasons it is not emitted bare: an unprefixed `cli` would be
# indistinguishable from the `harness` tag of the same name while ENG-1694 is
# still in flight, and `origin:` (ENG-1289) already set this convention one
# change earlier.
#
# NOTE for anyone querying it: tags are FILTERABLE, not groupable.
# ``dimensions: [{field: "tags"}]`` keys on the whole tag array as a tuple and
# returns roughly one row per trace. Use
# ``filters: [{column: "tags", operator: "any of", value: ["surface:web"], type: "arrayOptions"}]``
# and count, one query per surface.
SURFACE_TAG_PREFIX = "surface:"


def surface_tag(surface: str) -> str:
    """Render a surface as its Langfuse tag (``web`` -> ``surface:web``)."""
    return f"{SURFACE_TAG_PREFIX}{surface}"


@dataclass(frozen=True)
class TraceContext:
    """Identifiers attached to outbound LLM calls during a turn."""

    session_id: str | None = None
    turn_id: int | None = None
    harness: str | None = None
    # Where the user was: one of VALID_SURFACES, or None when the host did not
    # say. None is a real answer ("unknown host"), not a default to be guessed
    # at — the same reservation ``harness`` makes, and the reason ENG-1495 had
    # to stop the CLI reporting an empty string.
    surface: str | None = None
    # Optional, caller-supplied trace annotations forwarded verbatim to the
    # langfuse-style headers (see ``OpenAIProvider._build_trace_headers``).
    # `tags` are appended to ``Langfuse-Tags``; `metadata` is merged into
    # ``Langfuse-Metadata`` (built-in keys win on collision). Kept generic so
    # hosts can attach arbitrary correlation data — e.g. an eval harness adding
    # an eval-run id — without changing this structure.
    tags: tuple[str, ...] = ()
    metadata: dict[str, str] | None = None
    # True when the session has at least one active external datasource
    # connection, False when local-only, None when unknown.
    has_datasources: bool | None = None


_trace_ctx: ContextVar[TraceContext | None] = ContextVar(
    "anton_trace_ctx", default=None
)


def detached_from_session(ctx: TraceContext) -> TraceContext:
    """`ctx` for background work of the same turn, outside the conversation's session.

    The console marks a conversation failed when any call carrying its session
    fails, and a background call is one the turn does not depend on. Its
    conversation rides in the metadata instead, so the call stays joinable.
    """
    if not ctx.session_id:
        return ctx
    return replace(
        ctx,
        session_id=None,
        metadata={**(ctx.metadata or {}), "conversation_id": ctx.session_id},
    )


def get_trace_context() -> TraceContext | None:
    """Return the active trace context, or None if no turn is in flight."""
    return _trace_ctx.get()


def set_trace_context(ctx: TraceContext | None) -> Token:
    """Install a trace context for the current task; pair with `reset_trace_context`."""
    return _trace_ctx.set(ctx)


def reset_trace_context(token: Token) -> None:
    """Restore the previous trace context. Pass the token returned by `set_trace_context`."""
    _trace_ctx.reset(token)


def trace_context_to_json(ctx: TraceContext) -> str:
    """One-line form of `ctx`, sent to a scratchpad with each cell."""
    # default=str: a host's odd metadata value must not stop the cell being sent.
    fields = asdict(ctx)
    # Unknown stays off the wire, as before the field existed; the reader
    # defaults it back to None.
    if fields.get("has_datasources") is None:
        fields.pop("has_datasources", None)
    return json.dumps(fields, default=str)


def trace_context_from_json(text: str) -> TraceContext | None:
    """Inverse of `trace_context_to_json`; None for anything it cannot read."""
    try:
        fields = json.loads(text)
        return TraceContext(**{**fields, "tags": tuple(fields.get("tags") or ())})
    except (TypeError, ValueError, AttributeError):
        return None


# The LLMClient role (planning, coding, router) of the model call in flight, or
# JEV_CALL_ROLE for a Jev check, which runs on none of the client's models.
# A ContextVar rather than a provider attribute: one provider object can serve
# two roles (the router falls back to the coding provider).
_call_role: ContextVar[str | None] = ContextVar("anton_call_role", default=None)
JEV_CALL_ROLE = "decision"


def get_call_role() -> str | None:
    """Return the role of the model call in flight, or None outside one."""
    return _call_role.get()


@contextlib.contextmanager
def call_role(role: str):
    """Mark model calls made inside the block as serving `role`."""
    token = _call_role.set(role)
    try:
        yield
    finally:
        _call_role.reset(token)


# Semantic sub-pipeline of the model call in flight, emitted on outbound
# X-Fusion-Subpipeline headers so external routers do not scrape prompts.
_call_subpipeline: ContextVar[str | None] = ContextVar(
    "anton_call_subpipeline", default=None
)


def get_call_subpipeline() -> str | None:
    """Return the semantic sub-pipeline of the model call in flight, or None."""
    return _call_subpipeline.get()


@contextlib.contextmanager
def call_subpipeline(name: str):
    """Mark model calls made inside the block as belonging to sub-pipeline `name`."""
    token = _call_subpipeline.set(name)
    try:
        yield
    finally:
        _call_subpipeline.reset(token)


#: The sub-pipelines MindsHub's smart router knows: smart-fusion's VALID_SUBPIPELINES as of
#: v0.7.0 (mindshub_fusion/contract.py). Any other value is silently ignored there.
FUSION_SUBPIPELINES = frozenset({
    "main_planning", "artifact_discovery", "artifact_writer", "artifact_editor",
    "completion_verifier", "router_aux", "coding_other", "subagent",
})


def in_subpipeline(name: str):
    """Decorate an async function so its model calls belong to sub-pipeline `name`."""
    if name not in FUSION_SUBPIPELINES:
        raise ValueError(f"unknown fusion sub-pipeline: {name!r}")

    def decorate(fn):
        if not inspect.iscoroutinefunction(fn):
            raise TypeError(f"in_subpipeline needs an async function, got {fn!r}")

        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            with call_subpipeline(name):
                return await fn(*args, **kwargs)

        wrapper.fusion_subpipeline = name
        return wrapper
    return decorate


@contextlib.contextmanager
def tagged_trace(*tags: str):
    """Append `tags` to the active trace for the duration of the block (ENG-1390).

    For isolating ONE call site among the many that share an `LLMClient` entry
    point. Tags ride the ``Langfuse-Tags`` header, and tags are one of the few
    dimensions the Langfuse metrics API can group by — so a tagged call stays
    countable without reading trace payloads, which matters while ENG-1392 is
    redacting them.

    Deliberately a no-op rather than an error when there is nothing to annotate:
    no turn in flight (the CLI `turn()` path never installs a context), or a
    provider that ignores trace context entirely (anything but the
    MindsHub-routed OpenAI provider — a BYOK user on direct Anthropic has no
    gateway trace to tag in the first place). Callers can therefore annotate
    unconditionally without branching on either condition.
    """
    ctx = _trace_ctx.get()
    if ctx is None or not tags:
        yield
        return
    token = _trace_ctx.set(replace(ctx, tags=ctx.tags + tuple(tags)))
    try:
        yield
    finally:
        try:
            _trace_ctx.reset(token)
        except ValueError:
            # Cross-context teardown: when an abandoned async generator is
            # finalized, the cleanup can run in a COPIED context, where resetting
            # a token created elsewhere raises. `ChatSession.turn_stream` already
            # carries this exact guard (#309 review), where an unguarded reset
            # aborted a `finally` and dropped the whole turn's books. The copy
            # dies with the context, so there is nothing to restore.
            pass
