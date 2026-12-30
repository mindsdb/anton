from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar

from .effort import (
    SILENCE_COVERED_BUDGET,
    SILENT_TOKENS_PER_SECOND,
    STREAM_BUDGET_BY_EFFORT,
    stream_budget_for,
)
from .liveness import ModelCallTracker, current_turn_tracker
from .provider import (
    LLMProvider,
    LLMResponse,
    ModelCallTimeoutError,
    ProviderAuthError,
    StreamComplete,
    StreamEvent,
    StreamWebSources,
    StreamWebToolsDropped,
    TransientProviderError,
)
from .tracing import call_role
from .transport import stream_headers_deadline

if TYPE_CHECKING:
    from anton.config.settings import AntonSettings

    from .images import GeneratedImage, ReferenceImage

_T = TypeVar("_T")


@dataclass(frozen=True)
class ModelRoute:
    """The model and effort that replace a role's own for every call inside `model_route`.

    The calls keep their role's provider, so they reach the same endpoint.
    ``effort`` None sends no effort at all, not the role provider's own.
    """

    model: str
    effort: str | None = None


# Set by `model_route`. A ContextVar, so every call a pipeline makes, in the
# tasks it gathers too, asks for the route's model.
_MODEL_ROUTE: ContextVar[ModelRoute | None] = ContextVar("anton_model_route", default=None)


@contextlib.contextmanager
def model_route(route: ModelRoute | None) -> Iterator[None]:
    """Send every planning, coding and structured call inside to ``route``'s
    model and effort, whichever `LLMClient` makes it. None changes nothing.

    Enter it in a plain coroutine or around a single ``await``, never across a
    ``yield``: an async generator has no context of its own, so the route would
    leak to whatever consumes it.
    """
    if route is None:
        yield
        return
    token = _MODEL_ROUTE.set(route)
    try:
        yield
    finally:
        _MODEL_ROUTE.reset(token)


def routed_model() -> str | None:
    """The model `model_route` sends calls to here, or None outside one."""
    route = _MODEL_ROUTE.get()
    return route.model if route is not None else None


def asked_model(llm: object, role: str) -> str | None:
    """The model a call of ``role`` through ``llm`` asks for here: the route's
    inside `model_route`, else the role's own. None for a host client or a test
    double that names no model."""
    model = routed_model() or getattr(llm, "coding_model" if role == "coding" else "planning_model", None)
    return model if isinstance(model, str) else None


class _ProviderAuthConfirmation:
    """One immediate retry budget for a single logical provider call."""

    def __init__(self) -> None:
        self._available = True

    def take(self) -> bool:
        if not self._available:
            return False
        self._available = False
        return True


async def _call_with_auth_confirmation(
    operation: Callable[[], Awaitable[_T]],
    *,
    role: str,
) -> _T:
    """Retry one typed provider-auth refusal, then propagate the second."""
    confirmation = _ProviderAuthConfirmation()
    while True:
        try:
            return await operation()
        except ProviderAuthError as exc:
            if not confirmation.take():
                exc.role = role
                raise


async def _stream_with_auth_confirmation(
    operation: Callable[[], AsyncIterator[_T]],
    *,
    role: str,
) -> AsyncIterator[_T]:
    """Retry a pre-stream auth refusal without replaying emitted events."""
    confirmation = _ProviderAuthConfirmation()
    while True:
        yielded = False
        try:
            async for event in operation():
                yielded = True
                yield event
            return
        except ProviderAuthError as exc:
            # ProviderAuthError is produced from an HTTP 401 before a response
            # stream starts. Keep the guard anyway: if a future provider maps a
            # mid-stream event to this type, replaying would duplicate visible
            # text or tool-use events.
            if yielded or not confirmation.take():
                exc.role = role
                raise


def _resolve_openai_compatible_flavor(settings: AntonSettings) -> str:
    """Distinguish MindsHub/mdb.ai passthrough from a generic openai-compatible
    endpoint.

    ``AntonSettings.model_post_init`` derives ``openai_base_url`` from
    ``minds_url`` host-awarely: ``api.mindshub.ai`` serves the
    OpenAI-compatible API at ``/v1``, the legacy ``mdb.ai`` host at
    ``/api/v1`` (ENG-436). Both derivations, plus a ``minds_url`` that already
    carries its own suffix, mean the provider is talking to our gateway and
    can use the chat.completions native web-tool passthrough — it accepts
    ``{"type": "web_search"}`` / ``{"type": "fetch"}`` directly (matching the
    gateway's own ``GenericToolType``). Any other base URL is a generic
    third-party endpoint that needs the handler-dispatched fallback at the
    session layer.

    The ``/v1`` case was missing, so **every MindsHub install fell through to
    generic** and silently lost native web search — the session's fallback
    needs an Exa/Brave key that MindsHub users don't have (#317 review).
    Pinned by ``tests/test_openai_setup.py``.

    No new env var is introduced — we infer flavor purely from the existing
    config the setup flow already produces.
    """
    from .openai import OpenAIProvider

    base = (getattr(settings, "openai_base_url", None) or "").rstrip("/").lower()
    minds = (getattr(settings, "minds_url", None) or "").rstrip("/").lower()
    if minds and base in (minds, f"{minds}/v1", f"{minds}/api/v1"):
        return OpenAIProvider.FLAVOR_MINDS_PASSTHROUGH
    return OpenAIProvider.FLAVOR_OPENAI_COMPATIBLE_GENERIC


# Streamed history compaction is retried on a transient provider failure
# (the SDK does not retry one that drops after the 200).
_SUMMARIZE_STREAM_RETRIES = 2
_SUMMARIZE_STREAM_BACKOFF_S = 1.0
_SUMMARIZE_STREAM_MAX_DELAY_S = 10.0


class LLMClient:
    def __init__(
        self,
        *,
        planning_provider: LLMProvider,
        planning_model: str,
        coding_provider: LLMProvider,
        coding_model: str,
        router_provider: LLMProvider | None = None,
        router_model: str | None = None,
        max_tokens: int = 8192,
        model_call_idle_timeout_s: float = 600.0,
        model_response_headers_timeout_s: float = 90.0,
        image_model: str | None = None,
    ) -> None:
        self._planning_provider = planning_provider
        self._planning_model = planning_model
        self._coding_provider = coding_provider
        self._coding_model = coding_model
        # Router role: the cheap model that owns history
        # summarization (and, later, per-turn respond-vs-delegate gating).
        # Defaults to the coding role so hosts that construct LLMClient
        # directly (cowork-server) get behavior-preserving summarization
        # with no changes.
        self._router_auth_role = "router" if router_provider is not None else "coding"
        self._router_provider = router_provider or coding_provider
        self._router_model = router_model or coding_model
        # Calls through this client name their role per call (call_role). This
        # default covers calls a host makes on a provider directly. A provider
        # shared by two roles gets none: no role beats a wrong one.
        roles = (
            (planning_provider, "planning"),
            (coding_provider, "coding"),
            (self._router_provider, "router"),
        )
        for provider, role in roles:
            shared = sum(other is provider for other, _ in roles) > 1
            if provider is not None and not shared and getattr(provider, "trace_role", None) is None:
                with contextlib.suppress(AttributeError):
                    provider.trace_role = role
        self._max_tokens = max_tokens
        # ENG-1638: the model the planning provider last reported SERVING (the
        # `model` on its response), not the id we asked for. The session reads
        # it when building the RUNTIME IDENTITY block so the agent's answer to
        # "which model are you?" is what actually answered, not the alias in
        # settings. None until the first planning response arrives.
        self.last_served_model: str | None = None
        # ENG-1288: optional per-call usage observer. Every LLM call this
        # client makes — plan/plan_stream (planning), code + structured
        # coding calls like the completion verifier (coding), summarize/gate
        # (router) — reports (role, model, usage) here. The session installs
        # its per-turn cost accumulator; None means nobody is counting.
        # Accounting must never break a call: notification is wrapped and
        # swallowed (see _notify_usage).
        self.usage_listener = None  # Callable[[str, str, Usage], None] | None
        # Books which model answered each call (ENG-5543); set beside usage_listener.
        self.served_listener = None  # Callable[[str, str, str], None] | None
        # How long one model call may send nothing before it is stopped with
        # ModelCallTimeoutError. 0 or less turns the deadline off. A plain
        # attribute so the session can apply its own settings to a client the
        # host built.
        self.model_call_idle_timeout_s = model_call_idle_timeout_s
        # How long each HTTP attempt of a streamed call may wait for its
        # response headers before the attempt is dropped and the SDK sends it
        # again on a new connection (see `transport`). 0 or less turns it off.
        # A plain attribute for the same reason as the deadline above.
        self.model_response_headers_timeout_s = model_response_headers_timeout_s
        # Image role (ENG-4024): the model `generate_image` asks for. None
        # resolves per call (`resolve_image_model`). A plain attribute for the
        # same reason as the deadline above: the session applies its
        # `image_model` setting to a client the host built.
        self.image_model = image_model

    @property
    def call_tracker(self) -> ModelCallTracker | None:
        """The turn's open-call tracker, or None outside a turn.

        Each call captures it when it is issued. It lives in a ContextVar the
        session arms (``liveness.arm_turn_tracker``) rather than on this
        client, so work a turn leaves running after it ends cannot reach the
        next turn's tracker on a client the two turns share.
        """
        return current_turn_tracker()

    @staticmethod
    def _effective_effort(provider: LLMProvider) -> str | None:
        """The effort a call sends: a `model_route`'s inside one, else the provider's own."""
        route = _MODEL_ROUTE.get()
        return route.effort if route is not None else getattr(provider, "reasoning_effort", None)

    @staticmethod
    def _effort_kwargs(provider: LLMProvider) -> dict:
        """``reasoning_effort=`` for the provider call, only when a `model_route`
        changed it. A route with no effort over a provider that has one sends
        ``""``, so the provider sends none (`call_effort`)."""
        route = _MODEL_ROUTE.get()
        own = getattr(provider, "reasoning_effort", None)
        if route is None or route.effort == own:
            return {}
        return {"reasoning_effort": route.effort if route.effort is not None else ""}

    def _record_served_unless_routed(self, response) -> None:
        """`_record_served`, except for a call `model_route` sent to another
        model: the identity line names the agent's model, not the builder's."""
        if _MODEL_ROUTE.get() is None:
            self._record_served(response)

    def stream_budget(
        self, role: str = "planning", *, by_effort: Mapping[str, int] = STREAM_BUDGET_BY_EFFORT
    ) -> int:
        """Output budget a streamed call of ``role`` gets when it passes none.

        Only endpoints known to take large outputs get the effort table; any
        other keeps the client default. ``by_effort`` is the table, for a call
        that needs more room at an effort than the default table gives.
        """
        provider = self._coding_provider if role == "coding" else self._planning_provider
        if getattr(provider, "accepts_large_output", False) is not True:
            return self._max_tokens
        return stream_budget_for(self._effective_effort(provider), self._max_tokens, by_effort)

    async def aclose(self) -> None:
        """Close provider transports. The three roles may share objects."""
        seen: set[int] = set()
        for p in (self._planning_provider, self._coding_provider, self._router_provider):
            if p is None or id(p) in seen:
                continue
            seen.add(id(p))
            try:
                await p.aclose()
            except Exception:
                pass  # a cleanup-only failure must not break shutdown; cancellation propagates

    def _issue_listeners(self) -> tuple:
        """The usage and served listeners as armed now, captured when a call is issued."""
        return (self.usage_listener, self.served_listener)

    def _notify_usage(self, role: str, model: str, usage, listener=None, *, response=None) -> None:
        """Report one call's usage to the turn-cost accumulator.

        ``listener`` must be the reference captured when the call was ISSUED,
        not read here at completion time. End-of-turn fire-and-forget work
        (cerebellum flush, identity update, scratchpad consolidation) shares
        this client, so on a long-lived-session host a fast follow-up message
        arms turn N+1's listener while turn N's flush is still in flight —
        resolving late booked that usage into the wrong turn (#309 review).
        Captured-at-issue means background calls started while disarmed book
        nowhere, which is what ``turn_cost``'s docstring already promises.
        """
        usage_listener, served_listener = listener if isinstance(listener, tuple) else (listener, None)
        if usage_listener is not None:
            try:
                usage_listener(role, model, usage)
            except Exception:
                # A broken accumulator must never kill the turn it's counting.
                logging.getLogger(__name__).warning(
                    "usage_listener raised — turn cost undercounted", exc_info=True
                )
        # The answering model, to the served listener captured with the call (ENG-5543).
        served = getattr(response, "model", None)
        if served_listener is not None and isinstance(served, str) and served.strip():
            try:
                served_listener(role, model, served.strip())
            except Exception:
                logging.getLogger(__name__).warning("record_served raised", exc_info=True)

    def _idle_timeout_for(self, *, max_tokens: int) -> float | None:
        """The idle deadline for one call with this output budget, or None for none.

        The configured deadline, raised for a budget above
        `SILENCE_COVERED_BUDGET`, whose hidden thinking can outlast it: one
        second per `SILENT_TOKENS_PER_SECOND` tokens of the budget, so 655 s at
        65536 and 1280 s at 128000, never below the configured deadline. The
        providers raise their SDK read timeout to `LONGEST_SILENCE_S`, since on
        an endpoint that sends no keepalives a streamed call that goes quiet
        ends at the SDK's read timeout instead of this deadline.
        """
        idle_s = self.model_call_idle_timeout_s
        # `not idle_s > 0` rather than `idle_s <= 0`, so NaN reads as off.
        if idle_s is None or not idle_s > 0:
            return None
        if max_tokens > SILENCE_COVERED_BUDGET:
            return float(max(idle_s, max_tokens / SILENT_TOKENS_PER_SECOND))
        return float(idle_s)

    def _timed_out(
        self,
        *,
        role: str,
        model: str,
        idle_s: float,
        tracker: ModelCallTracker | None,
    ) -> ModelCallTimeoutError:
        """Build the deadline error, log it and latch it on the turn's tracker."""
        exc = ModelCallTimeoutError(role=role, model=model, idle_timeout_s=idle_s)
        logging.getLogger(__name__).warning(
            "model call stopped: role=%s model=%s sent no output for %.1fs",
            role, model, idle_s,
        )
        if tracker is not None:
            tracker.record_expiry(exc=exc)
        return exc

    def _stalled(self, *, role: str, model: str, idle_s: float) -> TransientProviderError:
        """The error for a stream that went quiet after it had started.

        Its connection was alive when the response began, so a whole deadline
        of silence after that is far more likely a connection that died
        without an error than a model that is still working (ENG-4884). It is
        raised as a dropped stream, which the session retries, and it is not
        latched: the retry gets a full deadline of its own.
        """
        logging.getLogger(__name__).warning(
            "model call stalled mid-response: role=%s model=%s sent no output for %.1fs; retrying",
            role, model, idle_s,
        )
        return TransientProviderError(
            "The model provider stopped responding partway through — trying again.",
            provider="The model provider",
            code="connection_error",
            session_backoff=True,
            model=model,
        )

    async def _guarded_call(
        self,
        *,
        operation: Callable[[], Awaitable[_T]],
        role: str,
        model: str,
        max_tokens: int,
    ) -> _T:
        """Await a non-streamed call under the idle deadline.

        The deadline covers the whole call, including the auth confirmation
        retry and the SDK's own retries inside ``operation``, because a
        non-streamed call sends nothing until it is done. A turn whose
        deadline already latched fails here, before the provider is reached.
        """
        tracker = self.call_tracker
        if tracker is not None:
            tracker.raise_if_expired()
        idle_s = self._idle_timeout_for(max_tokens=max_tokens)
        call = tracker.open(role=role, idle_timeout_s=idle_s) if tracker is not None else None
        try:
            if call is not None:
                call.awaiting = True
            if idle_s is None:
                with call_role(role):
                    return await operation()
            scope = asyncio.timeout(idle_s)
            try:
                async with scope:
                    with call_role(role):
                        return await operation()
            except TimeoutError:
                # Only our own expiry becomes a deadline error. A TimeoutError
                # from inside the call stays itself, and an outside cancel that
                # races the expiry stays a CancelledError.
                if scope.expired():
                    raise self._timed_out(
                        role=role, model=model, idle_s=idle_s, tracker=tracker
                    ) from None
                raise
        finally:
            if call is not None:
                tracker.close_call(call=call)

    async def _guarded_stream(
        self,
        *,
        make_stream: Callable[[], AsyncIterator[_T]],
        role: str,
        model: str,
        max_tokens: int,
        note: str | None = None,
    ) -> AsyncIterator[_T]:
        """Relay a streamed call, bounding each wait for the next event.

        The deadline restarts with every event. It wraps only the wait on the
        provider and never spans a ``yield``, so a slow consumer (a tool
        running between rounds, a host writing to its wire) is never charged
        to the model. For the same reason the call reports "awaiting" to the
        tracker only while it waits on the provider. A turn whose deadline
        already latched fails on the first event, before the provider is
        reached.

        Two silences are not a slow model, and neither ends the turn
        (ENG-4884). Each HTTP attempt gets ``model_response_headers_timeout_s``
        for its response headers, which every provider sends before the model
        starts thinking; an attempt over it is sent again on a new connection.
        And a deadline that runs out after the stream has sent events is
        raised as a dropped stream, which the session retries.
        """
        tracker = self.call_tracker
        if tracker is not None:
            tracker.raise_if_expired()
        idle_s = self._idle_timeout_for(max_tokens=max_tokens)
        headers_s = self.model_response_headers_timeout_s
        call = (
            tracker.open(role=role, idle_timeout_s=idle_s, note=note) if tracker is not None else None
        )
        stream = None
        produced = False
        try:
            stream = aiter(make_stream())
            while True:
                if call is not None:
                    call.awaiting = True
                try:
                    # Set around each wait, never across the yield, so neither
                    # can leak into the consumer's own calls.
                    if idle_s is None:
                        with call_role(role), stream_headers_deadline(headers_s):
                            event = await anext(stream)
                    else:
                        scope = asyncio.timeout(idle_s)
                        try:
                            async with scope:
                                with call_role(role), stream_headers_deadline(headers_s):
                                    event = await anext(stream)
                        except TimeoutError:
                            if not scope.expired():
                                raise
                            if produced:
                                raise self._stalled(role=role, model=model, idle_s=idle_s) from None
                            raise self._timed_out(
                                role=role, model=model, idle_s=idle_s, tracker=tracker
                            ) from None
                except StopAsyncIteration:
                    return
                finally:
                    if call is not None:
                        call.awaiting = False
                # Read off the headers, so it says nothing about the model answering.
                # Web sources are display only (ENG-6076): a host that ignores
                # them must see the same deadlines and retries as before.
                if not isinstance(event, (StreamWebToolsDropped, StreamWebSources)):
                    produced = True
                    if call is not None:
                        tracker.output(call=call)
                yield event
        finally:
            if call is not None:
                tracker.close_call(call=call)
            closer = getattr(stream, "aclose", None) if stream is not None else None
            if closer is not None:
                # Cleanup only: a failure here must not replace the primary
                # exception. Cancellation still propagates.
                with contextlib.suppress(Exception):
                    await closer()

    async def plan(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int | None = None,
        native_web_tools: set[str] | None = None,
    ) -> LLMResponse:
        listener = self._issue_listeners()
        budget = max_tokens or self._max_tokens
        effort_kw = self._effort_kwargs(self._planning_provider)
        model = asked_model(self, "planning")
        response = await self._guarded_call(
            operation=lambda: _call_with_auth_confirmation(
                lambda: self._planning_provider.complete(
                    model=model,
                    system=system,
                    messages=messages,
                    tools=tools,
                    max_tokens=budget,
                    native_web_tools=native_web_tools,
                    **effort_kw,
                ),
                role="planning",
            ),
            role="planning",
            model=model,
            max_tokens=budget,
        )
        self._notify_usage("planning", model, response.usage, listener, response=response)
        self._record_served_unless_routed(response)
        return response

    async def plan_stream(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int | None = None,
        native_web_tools: set[str] | None = None,
        wait_note: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """``wait_note`` leads the host's still-working line while this call waits."""
        listener = self._issue_listeners()
        budget = max_tokens or self.stream_budget("planning")
        effort_kw = self._effort_kwargs(self._planning_provider)
        # Read once, as the effort is: the whole stream asks for one model.
        model = asked_model(self, "planning")
        routed = _MODEL_ROUTE.get() is not None
        # aclosing: a caller that stops early closes the call now, not when
        # the abandoned generator is finalized.
        events = self._guarded_stream(
            make_stream=lambda: _stream_with_auth_confirmation(
                lambda: self._planning_provider.stream(
                    model=model,
                    system=system,
                    messages=messages,
                    tools=tools,
                    max_tokens=budget,
                    native_web_tools=native_web_tools,
                    **effort_kw,
                ),
                role="planning",
            ),
            role="planning",
            model=model,
            max_tokens=budget,
            note=wait_note,
        )
        async with contextlib.aclosing(events):
            async for event in events:
                if isinstance(event, StreamComplete):
                    self._notify_usage("planning", model, event.response.usage, listener, response=event.response)
                    if not routed:
                        self._record_served(event.response)
                yield event

    def _record_served(self, response) -> None:
        """Keep the last served model the planning provider reported.

        Only the planning role: it is the one talking to the user, so it is the
        one "which model are you?" is about. A response without the field
        leaves the previous value in place rather than erasing a known answer.
        """
        served = getattr(response, "model", None)
        if isinstance(served, str) and served.strip():
            self.last_served_model = served.strip()

    @property
    def planning_provider(self) -> LLMProvider:
        """The LLM provider used for planning / the user-facing turn loop."""
        return self._planning_provider

    @property
    def max_tokens(self) -> int:
        """Default output-token budget for calls that don't pass their own.

        Streamed calls that pass no budget use `stream_budget()` instead; this
        default stays the budget of every non-streamed call.

        Exposed so the session's truncation recovery can compare a
        response's ``output_tokens`` against the budget the call actually
        ran with (ENG-1042). This gate was added because the gateway once
        reported a normal stop at the cap (ENG-1082, fixed 2026-08-03); it is
        kept because a token count needs no dialect mapping and no provider
        can get it wrong.
        """
        return self._max_tokens

    @property
    def planning_model(self) -> str:
        """The model name used for planning / the user-facing turn loop."""
        return self._planning_model

    @property
    def coding_provider(self) -> LLMProvider:
        """The LLM provider used for coding/skill execution."""
        return self._coding_provider

    @property
    def coding_model(self) -> str:
        """The model name used for coding/skill execution."""
        return self._coding_model

    @property
    def router_provider(self) -> LLMProvider:
        """The LLM provider used for the cheap router (summarization) role."""
        return self._router_provider

    @property
    def router_model(self) -> str:
        """The model name used for the cheap router (summarization) role."""
        return self._router_model

    @property
    def image_provider(self) -> LLMProvider | None:
        """The provider image calls go out on, or None when no role has one.

        Images use the OpenAI images API, so only a role on an
        `OpenAIProvider` can carry them, with that role's endpoint and key. A
        role on MindsHub wins over another OpenAI endpoint. An all-Anthropic
        setup has none.
        """
        from .images import is_mindshub_endpoint
        from .openai import OpenAIProvider

        candidates = [
            p for p in (self._planning_provider, self._coding_provider, self._router_provider)
            if isinstance(p, OpenAIProvider)
        ]
        for provider in candidates:
            conn = provider.export_connection_info()
            if is_mindshub_endpoint(conn.flavor, conn.base_url):
                return provider
        return candidates[0] if candidates else None

    async def resolve_image_model(self) -> str:
        """The model an image call asks for: `image_model`, else the alias
        MindsHub's catalogue marks the default for the ``image`` role when the
        image provider is on MindsHub, else `images.DEFAULT_IMAGE_MODEL`."""
        from .images import DEFAULT_IMAGE_MODEL, is_mindshub_endpoint, resolve_image_model

        configured = self.image_model if isinstance(self.image_model, str) else None
        if configured and configured.strip():
            return configured.strip()
        provider = self.image_provider
        if provider is None:
            return DEFAULT_IMAGE_MODEL
        conn = provider.export_connection_info()
        mindshub = is_mindshub_endpoint(conn.flavor, conn.base_url)
        api_key = await provider.current_api_key() if mindshub else None
        return await asyncio.to_thread(
            resolve_image_model,
            None,
            base_url=conn.base_url,
            api_key=api_key,
            verify=conn.ssl_verify,
            mindshub=mindshub,
        )

    async def generate_image(
        self,
        *,
        prompt: str,
        size: str | None = None,
        quality: str | None = None,
        output_format: str | None = None,
        reference_images: tuple[ReferenceImage, ...] | list[ReferenceImage] = (),
        model: str | None = None,
    ) -> GeneratedImage:
        """One image on the image role: a generation, or an edit of ``reference_images``.

        Counted under the ``image`` role by the usage listener, traced under
        it, and held to the idle deadline like any other model call. Raises
        ImageGenerationError (``code="unavailable"`` when no role can make
        images), or ProviderAuthError after the one confirmation retry.
        """
        from .images import IMAGE_ROLE, ImageGenerationError

        listener = self._issue_listeners()
        provider = self.image_provider
        if provider is None:
            raise ImageGenerationError(
                "Image generation needs a MindsHub or OpenAI connection, and this setup has "
                "none, so no image was made.",
                code="unavailable",
            )
        model = model or await self.resolve_image_model()
        try:
            result = await self._guarded_call(
                operation=lambda: _call_with_auth_confirmation(
                    lambda: provider.generate_image(
                        model=model,
                        prompt=prompt,
                        size=size,
                        quality=quality,
                        output_format=output_format,
                        reference_images=reference_images,
                    ),
                    role=IMAGE_ROLE,
                ),
                role=IMAGE_ROLE,
                model=model,
                # An image call has no output budget; this keeps the configured deadline.
                max_tokens=0,
            )
        except ImageGenerationError as exc:
            # The provider answered, and billed, but sent no usable image.
            if exc.usage is not None:
                self._notify_usage(IMAGE_ROLE, model, exc.usage, listener)
            raise
        self._notify_usage(IMAGE_ROLE, model, result.usage, listener)
        return result

    async def code(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int | None = None,
        native_web_tools: set[str] | None = None,
    ) -> LLMResponse:
        listener = self._issue_listeners()
        budget = max_tokens or self._max_tokens
        effort_kw = self._effort_kwargs(self._coding_provider)
        model = asked_model(self, "coding")
        response = await self._guarded_call(
            operation=lambda: _call_with_auth_confirmation(
                lambda: self._coding_provider.complete(
                    model=model,
                    system=system,
                    messages=messages,
                    tools=tools,
                    max_tokens=budget,
                    native_web_tools=native_web_tools,
                    **effort_kw,
                ),
                role="coding",
            ),
            role="coding",
            model=model,
            max_tokens=budget,
        )
        self._notify_usage("coding", model, response.usage, listener, response=response)
        return response

    async def code_stream(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int | None = None,
        native_web_tools: set[str] | None = None,
        wait_note: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """``wait_note`` leads the host's still-working line while this call waits."""
        listener = self._issue_listeners()
        budget = max_tokens or self.stream_budget("coding")
        effort_kw = self._effort_kwargs(self._coding_provider)
        model = asked_model(self, "coding")
        events = self._guarded_stream(
            make_stream=lambda: _stream_with_auth_confirmation(
                lambda: self._coding_provider.stream(
                    model=model,
                    system=system,
                    messages=messages,
                    tools=tools,
                    max_tokens=budget,
                    native_web_tools=native_web_tools,
                    **effort_kw,
                ),
                role="coding",
            ),
            role="coding",
            model=model,
            max_tokens=budget,
            note=wait_note,
        )
        async with contextlib.aclosing(events):
            async for event in events:
                if isinstance(event, StreamComplete):
                    self._notify_usage("coding", model, event.response.usage, listener, response=event.response)
                yield event

    async def _summarize_streamed(
        self, *, system: str, messages: list[dict], budget: int
    ) -> LLMResponse:
        """One streamed history-compaction attempt (no retry)."""
        events = self._guarded_stream(
            make_stream=lambda: _stream_with_auth_confirmation(
                lambda: self._router_provider.stream(
                    model=self._router_model,
                    system=system,
                    messages=messages,
                    max_tokens=budget,
                ),
                role=self._router_auth_role,
            ),
            role="router",
            model=self._router_model,
            max_tokens=budget,
        )
        response: LLMResponse | None = None
        async with contextlib.aclosing(events):
            async for event in events:
                if isinstance(event, StreamComplete):
                    response = event.response
        if response is None:
            raise TransientProviderError(
                "Model stream ended without a completion response during history summarization.",
                provider="The model provider",
                code="truncated_stream",
                session_backoff=False,
                model=self._router_model,
            )
        return response

    async def summarize(
        self,
        *,
        system: str,
        messages: list[dict],
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """History-compaction call — runs on the cheap router role.

        Falls back to the coding role when no router model is configured
        (the router_* kwargs default to the coding role in __init__), so
        this is behavior-preserving unless a distinct model is selected.

        Real streaming providers (`supports_streamed_summarize`) run via
        ``stream()`` so large reasoning-model compactions avoid gateway
        non-streaming assembly timeouts (e.g. 110s non-streaming caps) and
        continuously refresh the idle-timeout watchdog as deltas arrive.
        """
        listener = self._issue_listeners()
        budget = max_tokens or self._max_tokens
        if getattr(self._router_provider, "supports_streamed_summarize", False) is True:
            # The SDK retries a failed request, but not one that drops after
            # the 200 (a mid-stream overload event, a dropped connection, a
            # truncated stream), so retry those here: a failed compaction
            # otherwise falls through to a hard truncate of the history. A
            # summary has no side effects until it completes, so a retry is
            # safe.
            for attempt in range(_SUMMARIZE_STREAM_RETRIES + 1):
                try:
                    response = await self._summarize_streamed(
                        system=system, messages=messages, budget=budget
                    )
                    break
                except TransientProviderError as exc:
                    if attempt >= _SUMMARIZE_STREAM_RETRIES:
                        raise
                    hint = exc.retry_after
                    # A hint longer than we will wait: retrying sooner only spends
                    # the attempts inside a window that is still closed, so fail
                    # now (the caller falls back) instead of clamping the hint.
                    if hint is not None and hint > _SUMMARIZE_STREAM_MAX_DELAY_S:
                        raise
                    curve = _SUMMARIZE_STREAM_BACKOFF_S * (attempt + 1)
                    # A hint is a floor on the wait, never a replacement for the curve.
                    await asyncio.sleep(max(float(hint), curve) if hint and hint > 0 else curve)
            self._notify_usage("router", self._router_model, response.usage, listener, response=response)
            return response

        response = await self._guarded_call(
            operation=lambda: _call_with_auth_confirmation(
                lambda: self._router_provider.complete(
                    model=self._router_model,
                    system=system,
                    messages=messages,
                    max_tokens=budget,
                ),
                role=self._router_auth_role,
            ),
            role="router",
            model=self._router_model,
            max_tokens=budget,
        )
        self._notify_usage("router", self._router_model, response.usage, listener, response=response)
        return response

    async def route(
        self,
        *,
        system: str,
        messages: list[dict],
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Lightweight classification/filtering call on the cheap router role.

        Falls back to the coding role when no distinct router model is configured
        (matching `summarize`).
        """
        listener = self._issue_listeners()
        budget = max_tokens or self._max_tokens
        response = await self._guarded_call(
            operation=lambda: _call_with_auth_confirmation(
                lambda: self._router_provider.complete(
                    model=self._router_model,
                    system=system,
                    messages=messages,
                    max_tokens=budget,
                ),
                role=self._router_auth_role,
            ),
            role=self._router_auth_role,
            model=self._router_model,
            max_tokens=budget,
        )
        self._notify_usage(self._router_auth_role, self._router_model, response.usage, listener, response=response)
        return response

    async def _generate_object_with(
        self,
        schema_class,
        *,
        provider: LLMProvider,
        model: str,
        role: str,
        system: str,
        messages: list[dict],
        max_tokens: int | None,
    ):
        """Internal: forced-tool-call structured output via any provider.

        Shared by `generate_object` (planning) and `generate_object_code`
        (coding). The schema-building/unwrapping logic is in
        `anton.core.llm.structured` so the scratchpad bridge can use the
        same primitives without depending on this class.
        """
        from anton.core.llm.structured import (
            build_structured_tool,
            forced_choice_key,
            looks_truncated,
            raise_unusable_tool_call,
            send_structured,
            unwrap_structured_response,
        )

        tool, validator_class, is_list = build_structured_tool(schema_class)

        budget = max_tokens or self._max_tokens
        effort_kw = self._effort_kwargs(provider)

        listener = self._issue_listeners()

        async def send(tool_choice: dict | None, prompt: str):
            response = await self._guarded_call(
                operation=lambda: _call_with_auth_confirmation(
                    lambda: provider.complete(
                        model=model,
                        system=prompt,
                        messages=messages,
                        tools=[tool],
                        tool_choice=tool_choice,
                        max_tokens=budget,
                        **effort_kw,
                    ),
                    role=role,
                ),
                role=role,
                model=model,
                max_tokens=budget,
            )
            # Count BEFORE the no-tool-call raise below: a structured call that
            # failed (and its bigger-budget retry) still spent real tokens
            # (ENG-1288). The role is PASSED, not inferred from model equality:
            # deployments exist where planning and coding resolve to the same
            # model (cowork-server's Gemini defaults are identical across all
            # three roles), and inference collapsed every generate_object_code
            # call — verifier verdicts, compaction, identity extraction — into
            # `planning`, defeating the split this exists to provide (#309 review).
            self._notify_usage(role, model, response.usage, listener, response=response)
            return response

        response = await send_structured(
            send, key=forced_choice_key(provider, model), tool=tool, system=system, budget=budget
        )

        # No call at all, or one whose arguments were cut mid-value. `repaired`
        # cannot wait for the validation branch below: the dict parses, and it
        # validates whenever the missing field is optional or defaulted, so a
        # half-written object would be returned as the model's answer.
        #
        # `parse_error` deliberately stays out of this check — it reaches the
        # validation branch, which classifies it only when the budget ran out
        # and otherwise lets the schema error through as itself.
        if not response.tool_calls or any(tc.repaired for tc in response.tool_calls):
            # Shared with the scratchpad's sync twin so both paths classify the
            # failure identically — see `raise_unusable_tool_call` (ENG-1081).
            raise_unusable_tool_call(response, tool_name=tool["name"], budget=budget)

        try:
            return unwrap_structured_response(
                response.tool_calls[0].input, validator_class, is_list
            )
        except Exception:
            # The budget can also run out *inside* the tool call's JSON, so
            # validation fails here instead. Same cause, same retry (ENG-1081).
            if looks_truncated(response, budget):
                raise_unusable_tool_call(
                    response, tool_name=tool["name"], budget=budget
                )
            raise

    async def generate_object(
        self,
        schema_class,
        *,
        system: str,
        messages: list[dict],
        max_tokens: int | None = None,
    ):
        """Generate a structured object using the *planning* provider.

        Forces the planning LLM to call a synthetic tool whose
        input_schema is derived from the Pydantic model. The tool's
        input is then validated through `model_validate`, returning a
        typed instance (or a list of instances for `list[Model]`).

        This is the right primitive for any code that wants structured
        output from the LLM. It is more reliable than asking for JSON
        in the response text because:

          - The LLM is *forced* (via `tool_choice`) to call the tool
          - The tool's input is constrained by the JSON schema
          - Pydantic catches any structural drift via `model_validate`

        Use this method for any structured-output operation that
        currently uses `plan()`. For operations that should use the
        cheaper coding model (memory compaction, identity extraction,
        anything that ran via `code()` previously), use
        `generate_object_code()` instead.

        Args:
            schema_class: A Pydantic `BaseModel` subclass, or a
                `list[Model]` annotation for a homogeneous list.
            system: System prompt for the call.
            messages: Conversation messages.
            max_tokens: Token budget. Defaults to `self._max_tokens`.

        Returns:
            An instance of `schema_class`, or a `list[Model]` when the
            input was a list annotation.

        Raises:
            StructuredOutputError: If the LLM fails to produce a tool call.
                A ``ValueError`` subclass, so callers that catch
                ``ValueError`` are unaffected. Check ``.truncated`` to tell a
                blown ``max_tokens`` budget (retry with more room) from a
                genuine failure (ENG-1081).
            pydantic.ValidationError: If the tool's input doesn't match
                the schema.

        The schema-building / unwrapping logic is shared with
        `_ScratchpadLLM.generate_object` (in `scratchpad_boot.py`) via
        `anton.core.llm.structured` — only the actual provider call
        differs between the two runtime contexts (async planning here,
        sync subprocess there).
        """
        return await self._generate_object_with(
            schema_class,
            provider=self._planning_provider,
            model=asked_model(self, "planning"),
            role="planning",
            system=system,
            messages=messages,
            max_tokens=max_tokens,
        )

    async def generate_object_code(
        self,
        schema_class,
        *,
        system: str,
        messages: list[dict],
        max_tokens: int | None = None,
    ):
        """Generate a structured object using the *coding* provider.

        Same forced-tool-call mechanism as `generate_object`, but routes
        through the coding provider/model. Use this when the operation
        is a fast, cheap structured task that previously called
        `code()` — e.g. memory compaction, identity extraction,
        scratchpad post-mortem analysis. The savings vs. the planning
        model add up across many small calls.
        """
        return await self._generate_object_with(
            schema_class,
            provider=self._coding_provider,
            model=asked_model(self, "coding"),
            role="coding",
            system=system,
            messages=messages,
            max_tokens=max_tokens,
        )

    async def generate_object_router(
        self,
        schema_class,
        *,
        system: str,
        messages: list[dict],
        max_tokens: int | None = None,
    ):
        """Generate a structured object using the cheap *router* provider.

        Falls back to the coding provider/role when no distinct router is
        configured, so hosts without a separate router stay behavior-identical.
        """
        return await self._generate_object_with(
            schema_class,
            provider=self._router_provider,
            model=self._router_model,
            role=self._router_auth_role,
            system=system,
            messages=messages,
            max_tokens=max_tokens,
        )

    @classmethod
    def from_settings(cls, settings: AntonSettings) -> LLMClient:
        from .openai import OpenAIProvider

        def build_anthropic(effort: str | None) -> LLMProvider:
            # Imported only when a role needs it: the SDK costs about a second
            # per pod turn under gVisor, and MindsHub turns never use it.
            from .anthropic import AnthropicProvider

            return AnthropicProvider(
                api_key=settings.anthropic_api_key,
                reasoning_effort=effort,
            )

        api_version = getattr(settings, "openai_api_version", None)
        compatible_flavor = _resolve_openai_compatible_flavor(settings)
        # Each factory takes the per-role effort so planning and coding stay
        # independent even when they resolve to the same provider type.
        providers = {
            "anthropic": build_anthropic,
            "openai": lambda effort: OpenAIProvider(
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
                ssl_verify=settings.minds_ssl_verify,
                api_version=api_version,
                flavor=OpenAIProvider.FLAVOR_OPENAI,
                reasoning_effort=effort,
            ),
            "openai-compatible": lambda effort: OpenAIProvider(
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
                ssl_verify=settings.minds_ssl_verify,
                api_version=api_version,
                supports_vision=True,
                # vision_format defaults to "openai" — every gateway we route
                # openai-compatible requests through (MindsHub/mdb.ai included)
                # already normalizes a standard OpenAI image_url block into
                # whatever the resolved backend natively needs (Anthropic,
                # Responses API, ...). Guessing "anthropic" from the base-URL
                # host here used to assume every model behind that host was
                # Claude, which broke non-Claude models sharing the same
                # gateway (ENG-1992: MindsHub Air screenshots 400'd because
                # this sent Anthropic-shaped image blocks to an OpenAI
                # Responses-backed model).
                flavor=compatible_flavor,
                reasoning_effort=effort,
            ),
        }

        planning_factory = providers.get(settings.planning_provider)
        coding_factory = providers.get(settings.coding_provider)

        if planning_factory is None:
            raise ValueError(f"Unknown planning provider: {settings.planning_provider}")
        if coding_factory is None:
            raise ValueError(f"Unknown coding provider: {settings.coding_provider}")

        # Router role: the cheap model for summarization (and later gating).
        # Optional override; unset falls back to the coding provider/model
        # inside __init__. No reasoning effort: summarization is a single
        # cheap call.
        router_provider = None
        router_provider_name = getattr(settings, "router_provider", None)
        if router_provider_name:
            router_factory = providers.get(router_provider_name)
            if router_factory is None:
                raise ValueError(f"Unknown router provider: {router_provider_name}")
            router_provider = router_factory(None)

        return cls(
            planning_provider=planning_factory(
                getattr(settings, "planning_reasoning_effort", None)
            ),
            planning_model=settings.planning_model,
            coding_provider=coding_factory(
                getattr(settings, "coding_reasoning_effort", None)
            ),
            coding_model=settings.coding_model,
            router_provider=router_provider,
            router_model=getattr(settings, "router_model", None),
            max_tokens=getattr(settings, "max_tokens", 8192),
            model_call_idle_timeout_s=getattr(settings, "model_call_idle_timeout_s", 600.0),
            model_response_headers_timeout_s=getattr(
                settings, "model_response_headers_timeout_s", 90.0
            ),
            image_model=getattr(settings, "image_model", None),
        )
