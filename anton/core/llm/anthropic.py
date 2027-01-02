from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import NoReturn

import anthropic

from .call_usage import CallStart, valid_count
from .effort import LONGEST_SILENCE_S
from .transport import model_http_client
from .prompt_builder import SESSION_CONTEXT_MARKER, VOLATILE_CONTEXT_MARKER
from .provider import register_provider, safe_parse_tool_input, unregister_provider
from .provider import (
    ContextOverflowError,
    LLMProvider,
    LLMResponse,
    ProviderAuthError,
    ProviderConnectionInfo,
    ProviderErrorBody,
    STREAM_DROP_ERROR,
    StreamComplete,
    StreamEvent,
    StreamReasoningDelta,
    StreamTextDelta,
    StreamToolUseDelta,
    StreamToolUseEnd,
    StreamToolUseStart,
    ToolCall,
    TransientProviderError,
    Usage,
    call_effort,
    classify_404,
    classify_content_rejection,
    classify_markup_bad_request,
    classify_transient,
    log_transient_provider_error,
    retry_after_seconds,
    compute_context_pressure,
    ensure_replayable_tool_call,
    mindshub_billing_stop,
    mindshub_model_restriction,
    raise_on_empty_response,
)
from .web_sources import WebSourcesCollector, anthropic_cite, anthropic_search_results, field_of

logger = logging.getLogger(__name__)


def _raise_for_bad_request(exc: anthropic.BadRequestError) -> None:
    """Classify the 400s we can name. Returns when we cannot, so the caller
    re-raises the SDK error exactly as it does today.

    The openai.py twin carries the full rationale; the trap is identical here.
    ``BadRequestError`` subclasses ``APIStatusError``, so the clause below
    matches a 400 first and its bare ``raise`` re-raises out of the whole
    ``try`` — ``_raise_for_status_error`` never sees a 400, on either provider.
    """
    # First, because the checks below read the body as an API error and a
    # markup body is not one.
    misrouted = classify_markup_bad_request(exc.body)
    if misrouted is not None:
        raise misrouted from exc

    msg = str(exc).lower()
    if "prompt is too long" in msg or "context limit" in msg:
        raise ContextOverflowError(str(exc)) from exc

    parsed = ProviderErrorBody.parse(exc.body)
    content = classify_content_rejection(
        error_type=parsed.envelope.type or parsed.top.type,
        message=parsed.envelope.message or parsed.top.message,
        param=parsed.envelope.param or parsed.top.param,
    )
    if content is not None:
        raise content from exc


def _raise_for_status_error(
    exc: anthropic.APIStatusError, *, provider: str = "Anthropic", model: str = "",
) -> NoReturn:
    """Map an Anthropic HTTP error onto anton's typed/curated exceptions.

    Shared by ``complete`` and ``stream`` so the mapping can't drift (the two
    were byte-identical copy-paste before ENG-673). Order matters — permanent
    failures are classified first; only what's left is offered to the transient
    classifier, and the generic "unavailable" copy is the last resort.

    - 401 → ProviderAuthError (canonical provider-credential refusal).
    - 402/429 with an M3 gate billing code (``wallet_empty`` /
      ``included_allowance_exhausted`` / ``free_air_daily_spend_fuse_exceeded`` /
      ``budget_exceeded`` / ``window_allowance_exhausted``, body or X-MindsHub-Reason
      header), and a 403 ``model_not_in_tier`` → the matching TokenLimitExceeded
      subclass from ``mindshub_billing_stop`` (ENG-1169). Code-exact: BYOK
      402s stay generic.
    - 403 with the gateway's ``model_restricted`` deny detail
      (``X-MindsHub-Deny-Detail`` header or ``error.deny_detail``)
      → ModelRestrictedError from ``mindshub_model_restriction`` (``zdr_restricted`` and
      ``workspace_read_only`` get their own types there). A 403
      ``permission_denied`` without the detail stays generic.
    - 404 → ModelUnavailableError or EndpointConfigurationError via the
      shared ``classify_404`` (ENG-1139) — permanent, non-duplicated copy
      instead of the generic "temporarily unavailable, try again".
    - overloaded/api_error (incl. the mid-stream HTTP-200 case), 5xx, any 429
      without a billing code (one whose body carries only a FastAPI ``detail``
      included) → TransientProviderError (retryable — see ENG-673).
    - anything else → the generic "temporarily unavailable" ConnectionError.
    """
    if exc.status_code == 401:
        raise ProviderAuthError(
            "Invalid API key — check your ANTHROPIC_API_KEY environment variable."
        ) from exc

    body = exc.body if isinstance(exc.body, dict) else {}
    parsed = ProviderErrorBody.parse(body)

    # MindsHub M3 billing taxonomy, through the helper the openai twin uses so
    # the mapping can't drift. The gateway's Anthropic lane re-envelopes a gate
    # denial with only `error.type` and `error.message`, so the body code never
    # reaches this mapper from the gateway. The lane passes the X-MindsHub-*
    # headers through: the reason arrives on X-MindsHub-Reason and the reset
    # instant on X-MindsHub-Reset-At, and `mindshub_billing_stop` reads both.
    # A body code from a sender that keeps it maps the same way. A BYOK
    # Anthropic billing error carries neither carrier and stays generic.
    # `mindshub_billing_stop` also owns the origin gate: both carriers are
    # third-party controlled on a BYOK endpoint.
    billing_stop = mindshub_billing_stop(exc=exc, body=body, status_code=exc.status_code)
    if billing_stop is not None:
        raise billing_stop from exc

    # An org admin's model rule, through the helper the openai twin uses so the
    # mapping can't drift. The Anthropic SDK keeps the wire envelope, so the
    # body copy of the deny detail sits at `error.deny_detail` here. A 403
    # `permission_denied` without the detail stays generic.
    restriction = mindshub_model_restriction(
        exc=exc, body=body, status_code=exc.status_code, model=model,
    )
    if restriction is not None:
        raise restriction from exc

    # Read UNGATED, for the velocity check below only: a velocity limit is not
    # a billing verdict, so the origin gate does not apply to it.
    raw_gate_reason = ""
    if getattr(exc, "response", None) is not None:
        raw_gate_reason = exc.response.headers.get("x-mindshub-reason", "")

    # A 404 from the Anthropic Messages API means the model isn't recognized
    # (there's no alternate route to misconfigure on this fixed endpoint) —
    # ``error.type="not_found_error"`` is Anthropic's own signal. Shared
    # classifier with the openai.py mapper (ENG-1139) so the wording — and
    # the "permanent, switch models" framing instead of the misleading
    # "temporarily unavailable, try again" — can't drift between providers.
    if exc.status_code == 404:
        raise classify_404(
            model,
            message=parsed.envelope.message or parsed.top.message,
            error_type=parsed.envelope.type,
        ) from exc

    # A permanent rejection of the request's OWN content — the wrong SHAPE
    # (ENG-1992) or an image too large for the model (ENG-2689). Retrying the
    # identical request fails identically every time, so it must never reach
    # the transient classifier or the generic "try again in a moment" copy
    # below. Shared with the openai.py mapper (see classify_content_rejection)
    # so the heuristic and its wording can't drift: until ENG-2689 this branch
    # existed only there, which left BYOK Anthropic users with the raw bug —
    # four identical retries and a message telling them to try again.
    _content = classify_content_rejection(
        error_type=parsed.envelope.type or parsed.top.type,
        message=parsed.envelope.message or parsed.top.message,
        param=parsed.envelope.param or parsed.top.param,
    )
    if _content is not None:
        raise _content from exc

    # Body `code` in both dialects — the SDK may deliver the wire envelope
    # unmodified, unlike the openai client which peels it.
    _body_code = parsed.code
    # ENG-1537: a session wait needs POSITIVE evidence of a velocity limit —
    # our gateway names it on the reason header and in the body code. Anything
    # else (a bare 429, a provider quota in an unrecognised dialect) keeps the
    # old fail-fast path rather than burning the budget on a limit that may not
    # clear.
    # Ungated — see the openai twin: velocity is not a billing verdict.
    _velocity = raw_gate_reason == "rate_limited" or _body_code == "rate_limited"
    transient = classify_transient(
        exc.status_code, body, provider=provider, model=model,
        retry_after=retry_after_seconds(exc),
        velocity_confirmed=_velocity,
    )
    if transient is not None:
        log_transient_provider_error(logger=logger, error=transient)
        raise transient from exc

    raise ConnectionError(
        f"Server returned {exc.status_code} — the LLM endpoint may be "
        "temporarily unavailable. Try again in a moment."
    ) from exc

# Native server-side web tool type strings exposed by the Anthropic Messages API.
# The model invokes these inside the provider — Anton's tool-dispatch loop never
# sees a tool_use for them; the model's final text content already incorporates
# the search/fetch results. Bump these constants when newer revisions ship.
ANTHROPIC_WEB_SEARCH_TOOL_TYPE = "web_search_20250305"
ANTHROPIC_WEB_FETCH_TOOL_TYPE = "web_fetch_20250910"
# web_fetch is gated behind a beta header; web_search is GA and needs no header.
ANTHROPIC_WEB_FETCH_BETA_HEADER = "web-fetch-2025-09-10"


def _build_native_web_tools(
    native_web_tools: set[str] | None,
) -> tuple[list[dict], list[str]]:
    """Translate the unified web-tool set into Anthropic server-tool entries.

    Returns ``(tool_entries, beta_headers)`` — entries to append to the
    Messages API ``tools`` array, and any ``anthropic-beta`` header values that
    must be set for the call.
    """
    if not native_web_tools:
        return [], []
    entries: list[dict] = []
    beta: list[str] = []
    if "web_search" in native_web_tools:
        entries.append({"type": ANTHROPIC_WEB_SEARCH_TOOL_TYPE, "name": "web_search"})
    if "web_fetch" in native_web_tools:
        entries.append({"type": ANTHROPIC_WEB_FETCH_TOOL_TYPE, "name": "web_fetch"})
        beta.append(ANTHROPIC_WEB_FETCH_BETA_HEADER)
    return entries, beta


# Anthropic caches only prefixes that end at a marked block, at most 4 marks
# per request. Thinking blocks cannot carry a mark.
_CACHE_CONTROL = {"type": "ephemeral"}
_UNMARKABLE_BLOCKS = frozenset({"thinking", "redacted_thinking"})


def _cached_system(system: str) -> str | list[dict]:
    """The system prompt as text blocks with cache marks on universal and
    project-static boundaries.

    Split at `SESSION_CONTEXT_MARKER` (universal cross-project cache) and
    `VOLATILE_CONTEXT_MARKER` (project-static cross-conversation cache), leaving
    the volatile per-conversation tail unmarked to stay within Anthropic's
    4-mark limit.
    """
    if not system:
        return system
    blocks: list[dict] = []
    if system.count(SESSION_CONTEXT_MARKER) == 1:
        static, rest = system.split(SESSION_CONTEXT_MARKER, 1)
        if rest.count(VOLATILE_CONTEXT_MARKER) == 1:
            project_part, volatile_part = rest.split(VOLATILE_CONTEXT_MARKER, 1)
            if static:
                blocks.append({"type": "text", "text": static, "cache_control": _CACHE_CONTROL})
            if project_part.strip():
                blocks.append({
                    "type": "text",
                    "text": SESSION_CONTEXT_MARKER + project_part,
                    "cache_control": _CACHE_CONTROL,
                })
                blocks.append({"type": "text", "text": VOLATILE_CONTEXT_MARKER + volatile_part})
            else:
                blocks.append({
                    "type": "text",
                    "text": SESSION_CONTEXT_MARKER + project_part + VOLATILE_CONTEXT_MARKER + volatile_part,
                })
        else:
            for p in (static, SESSION_CONTEXT_MARKER + rest):
                if p:
                    blocks.append({"type": "text", "text": p, "cache_control": _CACHE_CONTROL})
    elif system.count(VOLATILE_CONTEXT_MARKER) == 1:
        static, volatile_part = system.split(VOLATILE_CONTEXT_MARKER, 1)
        if static:
            blocks.append({"type": "text", "text": static, "cache_control": _CACHE_CONTROL})
        blocks.append({"type": "text", "text": VOLATILE_CONTEXT_MARKER + volatile_part})
    else:
        blocks.append({"type": "text", "text": system, "cache_control": _CACHE_CONTROL})
    return blocks


def _cached_messages(messages: list[dict]) -> list[dict]:
    """A copy of ``messages`` with a cache mark on the last message.

    The caller's history is not modified: a mark left on an old message would
    count against the 4-mark limit on every later request.
    """
    if not messages:
        return messages
    last = messages[-1]
    content = last.get("content")
    if isinstance(content, str) and content:
        blocks = [{"type": "text", "text": content, "cache_control": _CACHE_CONTROL}]
    elif isinstance(content, list):
        blocks = list(content)
        for i in range(len(blocks) - 1, -1, -1):
            block = blocks[i]
            if isinstance(block, dict) and block.get("type") not in _UNMARKABLE_BLOCKS:
                blocks[i] = {**block, "cache_control": _CACHE_CONTROL}
                break
        else:
            return messages
    else:
        return messages
    return [*messages[:-1], {**last, "content": blocks}]


def _usage_count(usage: object, field: str) -> int:
    """A cache token count from usage; 0 when absent (older SDKs) or not a number."""
    value = getattr(usage, field, 0)
    return value if valid_count(value) else 0


# The SDK's own 600 s read timeout would end a call that thinks in silence for
# longer, before anton's own deadline (`LLMClient._idle_timeout_for`) does.
_SDK_TIMEOUT = anthropic.Timeout(LONGEST_SILENCE_S, connect=5.0)


class AnthropicProvider(LLMProvider):
    name: str = "anthropic"

    async def aclose(self) -> None:
        client = getattr(self, "_client", None)
        if client is not None:
            await client.close()
        unregister_provider(self)

    @property
    def accepts_large_output(self) -> bool:
        return True

    @property
    def supports_streamed_summarize(self) -> bool:
        return True

    def native_web_tools(self) -> set[str]:
        # Anthropic's Messages API ships both server-side web_search and
        # web_fetch tools; we route both through the provider when enabled.
        return {"web_search", "web_fetch"}

    def __init__(
        self, api_key: str | None = None, reasoning_effort: str | None = None
    ) -> None:
        self._api_key = api_key
        # Opaque effort level forwarded as ``output_config={"effort": ...}`` on
        # every call when set (None = the model's default). Sent via ``extra_body``
        # rather than a typed kwarg so it doesn't depend on the resolved
        # ``anthropic`` SDK version exposing ``output_config`` as a parameter
        # (the Stainless client rejects unknown kwargs, which would otherwise be a
        # hard TypeError on older SDKs the moment an effort is set).
        self._reasoning_effort = reasoning_effort
        kwargs = {}
        if api_key:
            kwargs["api_key"] = api_key
        self._client = anthropic.AsyncAnthropic(
            **kwargs,
            timeout=_SDK_TIMEOUT,
            http_client=model_http_client(anthropic.DefaultAsyncHttpxClient),
        )
        register_provider(self)

    def export_connection_info(self) -> ProviderConnectionInfo:
        return ProviderConnectionInfo(provider=self.name, api_key=self._api_key)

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
    ) -> LLMResponse:
        web_entries, beta_headers = _build_native_web_tools(native_web_tools)
        merged_tools = list(tools or []) + web_entries

        kwargs: dict = {
            "model": model,
            "max_tokens": max_tokens,
            "system": _cached_system(system),
            # No mark on the messages: one-off calls (structured output,
            # compaction) never send the same history again. The planning
            # loop goes through stream(), which marks them.
            "messages": messages,
        }
        if merged_tools:
            kwargs["tools"] = merged_tools
        if tool_choice:
            kwargs["tool_choice"] = tool_choice
        effort = call_effort(reasoning_effort, self._reasoning_effort)
        if effort:
            kwargs["extra_body"] = {"output_config": {"effort": effort}}
        if beta_headers:
            # Anthropic accepts a comma-separated list of beta features.
            kwargs["extra_headers"] = {"anthropic-beta": ",".join(beta_headers)}

        started = CallStart()
        try:
            response = await self._client.messages.create(**kwargs)
        except anthropic.BadRequestError as exc:
            _raise_for_bad_request(exc)
            raise
        except anthropic.APIStatusError as exc:
            _raise_for_status_error(exc, model=model)
        except anthropic.APIConnectionError as exc:
            # Transient, but the SDK already retries connection errors at the
            # transport layer — so classify honestly and fail fast rather than
            # stacking the session budget on top (ENG-673).
            raise TransientProviderError(
                "Could not reach Anthropic — check your connection or try again in a moment.",
                provider="Anthropic", code="connection_error", session_backoff=False,
                model=model,
            ) from exc

        raw_usage = getattr(response, "usage", None)
        input_tokens = _usage_count(raw_usage, "input_tokens")
        # Anthropic reports cache activity as separate fields and its
        # input_tokens already excludes them — pass through as-is.
        cache_read_tokens = _usage_count(raw_usage, "cache_read_input_tokens")
        cache_creation_tokens = _usage_count(raw_usage, "cache_creation_input_tokens")
        usage = Usage(
            input_tokens=input_tokens,
            output_tokens=_usage_count(raw_usage, "output_tokens"),
            final_usage=valid_count(getattr(raw_usage, "input_tokens", None))
            and valid_count(getattr(raw_usage, "output_tokens", None)),
            # Cached tokens still fill the context window.
            context_pressure=compute_context_pressure(
                model, (input_tokens or 0) + cache_read_tokens + cache_creation_tokens
            ),
            cache_read_tokens=cache_read_tokens,
            cache_creation_tokens=cache_creation_tokens,
        )
        usage.web_search_requests = _usage_count(getattr(raw_usage, "server_tool_use", None), "web_search_requests")
        usage.reasoning_tokens = _usage_count(raw_usage, "reasoning_tokens")
        usage.finish(started, reply_id=getattr(response, "id", None))
        self.log_usage(model=model, usage=usage, served_model=getattr(response, "model", None),
                       diagnostic=raw_usage is not None)

        content_text = ""
        tool_calls: list[ToolCall] = []
        # Display only (ENG-6076): the pages a native search found, for the host.
        web_sources = WebSourcesCollector()

        for block in response.content:
            if block.type == "text":
                content_text += block.text
                anthropic_cite(web_sources, getattr(block, "citations", None))
            elif block.type == "server_tool_use" and getattr(block, "name", None) == "web_search":
                web_sources.query(getattr(block, "id", None), field_of(getattr(block, "input", None), "query"))
            elif block.type == "web_search_tool_result":
                web_sources.results(getattr(block, "tool_use_id", None), anthropic_search_results(block))
            elif block.type == "tool_use":
                # Anthropic's reader has no empty-id BUFFER path — a missing
                # `content_block_start` appends nothing at all — but `block.id`
                # is written straight through, so a relay that sends a blank id
                # produces the identical poisoned history (ENG-2420). The guard
                # belongs on the VALUE, not on the missing-start case.
                tool_calls.append(ensure_replayable_tool_call(
                    ToolCall(id=block.id, name=block.name, input=block.input)
                ))

        # The SDK hands back an already-parsed `input`, so unlike the streaming
        # path there is no raw JSON to check: `stop_reason` is the only evidence
        # that the last call's arguments (blocks arrive in order) are unfinished.
        if response.stop_reason == "max_tokens" and tool_calls:
            tool_calls[-1].repaired = True


        raise_on_empty_response(
            content=content_text, tool_calls=tool_calls,
            stop_reason=response.stop_reason, provider="Anthropic", model=model,
        )

        web_sources.finish()
        return LLMResponse(
            content=content_text,
            tool_calls=tool_calls,
            usage=usage,
            stop_reason=response.stop_reason,
            model=getattr(response, "model", None),
            web_sources=tuple(web_sources.events),
        )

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
        from .tracing import get_call_role

        web_entries, beta_headers = _build_native_web_tools(native_web_tools)
        # Without the flag Anthropic buffers a tool argument until the whole
        # value is generated, so a large argument (a file body) arrives as one
        # burst after a long silence. Server tools do not accept it.
        streamed_tools = [
            {**tool, "eager_input_streaming": True} if "input_schema" in tool else tool
            for tool in tools or []
        ]
        merged_tools = streamed_tools + web_entries

        # One-off compaction calls (`router` role) never resend the same
        # transcript, so skip message-level cache breakpoints (matching `complete`).
        is_router_call = (get_call_role() or self.trace_role) == "router"
        kwargs: dict = {
            "model": model,
            "max_tokens": max_tokens,
            "system": _cached_system(system),
            "messages": messages if is_router_call else _cached_messages(messages),
        }
        if merged_tools:
            kwargs["tools"] = merged_tools
        effort = call_effort(reasoning_effort, self._reasoning_effort)
        if effort:
            kwargs["extra_body"] = {"output_config": {"effort": effort}}
        if beta_headers:
            kwargs["extra_headers"] = {"anthropic-beta": ",".join(beta_headers)}

        content_text = ""
        tool_calls: list[ToolCall] = []
        input_tokens = 0
        output_tokens = 0
        cache_read_tokens = 0
        cache_creation_tokens = 0
        stop_reason: str | None = None
        served_model: str | None = None  # from message_start (ENG-1638)

        reply_id = None
        web_search_requests = 0
        reasoning_tokens = 0
        started = CallStart()

        # Track content blocks by index for tool correlation
        blocks: dict[int, dict] = {}
        # Display only (ENG-6076): the pages a native search found, yielded
        # as StreamWebSources when they arrive, citations once the text ends.
        web_sources = WebSourcesCollector()

        # True once the 200 stream has been established. Anything that fails
        # AFTER this point is mid-stream: the SDK's retry wrapper already
        # returned, so it never retried — the session must (ENG-673). A failure
        # BEFORE this (request establishment) was already SDK-retried → fail fast.
        stream_started = False
        usage_seen = False
        input_known = False
        final_usage = False

        try:
            # Raw events, not `messages.stream()`: that helper re-parses the
            # partial tool JSON on every event and raises on malformed input,
            # which eager input streaming can produce. The loop below collects
            # and repairs arguments itself.
            async with await self._client.messages.create(**kwargs, stream=True) as stream:
                stream_started = True
                async for event in stream:
                    if event.type == "message_start":
                        served_model = getattr(event.message, "model", None) or served_model
                        reply_id = getattr(event.message, "id", None)
                        usage = getattr(event.message, "usage", None)
                        usage_seen = usage is not None
                        web_search_requests = _usage_count(getattr(usage, "server_tool_use", None), "web_search_requests")
                        reasoning_tokens = _usage_count(usage, "reasoning_tokens")
                        input_known = valid_count(getattr(usage, "input_tokens", None))
                        input_tokens = _usage_count(usage, "input_tokens")
                        output_tokens = _usage_count(usage, "output_tokens")
                        cache_read_tokens = _usage_count(usage, "cache_read_input_tokens")
                        cache_creation_tokens = _usage_count(usage, "cache_creation_input_tokens")

                    elif event.type == "content_block_start":
                        idx = event.index
                        block = event.content_block
                        if block.type == "tool_use":
                            blocks[idx] = {
                                "type": "tool_use",
                                "id": block.id,
                                "name": block.name,
                                "json_parts": [],
                                # Same record-don't-re-derive rule as both
                                # OpenAI readers. Nothing updates id/name after
                                # this on the Anthropic path, so the two are
                                # equivalent here today — the flag keeps them
                                # equivalent if that ever changes.
                                "started": False,
                            }
                            # Gated like both OpenAI readers, which this path
                            # did not match. Unguarded, a blank id opened a UI
                            # step keyed "" that nothing could retire: the
                            # marker that actually closes a step carries the
                            # call's id, which is now the MINTED one
                            # (review: pnewsam on #471).
                            if block.id and block.name:
                                blocks[idx]["started"] = True
                                yield StreamToolUseStart(id=block.id, name=block.name)
                        elif block.type in ("thinking", "redacted_thinking"):
                            # Adaptive thinking (triggered by output_config.effort,
                            # set above when the call has an effort)
                            # — the model's own reasoning, not the final answer.
                            blocks[idx] = {"type": "thinking"}
                        elif block.type == "server_tool_use" and getattr(block, "name", None) == "web_search":
                            # A native search; its input (the query) streams
                            # like a tool's. Never a step of its own here. A
                            # native web_fetch is not a search, and stays text.
                            blocks[idx] = {"type": "server_tool_use", "id": getattr(block, "id", None),
                                           "input": getattr(block, "input", None), "json_parts": []}
                        else:
                            blocks[idx] = {"type": "text"}
                            if block.type == "web_search_tool_result":
                                found = web_sources.results(
                                    getattr(block, "tool_use_id", None), anthropic_search_results(block),
                                )
                                if found is not None:
                                    yield found
                            else:
                                anthropic_cite(web_sources, getattr(block, "citations", None))

                    elif event.type == "content_block_delta":
                        idx = event.index
                        delta = event.delta
                        if delta.type == "text_delta":
                            content_text += delta.text
                            yield StreamTextDelta(text=delta.text)
                        elif delta.type == "input_json_delta":
                            info = blocks.get(idx, {})
                            if info.get("type") == "tool_use":
                                info["json_parts"].append(delta.partial_json)
                                yield StreamToolUseDelta(
                                    id=info["id"], json_delta=delta.partial_json
                                )
                            elif info.get("type") == "server_tool_use":
                                info["json_parts"].append(delta.partial_json)
                        elif delta.type == "citations_delta":
                            anthropic_cite(web_sources, getattr(delta, "citation", None))
                        elif delta.type == "thinking_delta":
                            yield StreamReasoningDelta(text=delta.thinking)
                        # signature_delta carries only a verification signature
                        # for the thinking block, no user-facing text — ignored.

                    elif event.type == "content_block_stop":
                        idx = event.index
                        info = blocks.get(idx, {})
                        if info.get("type") == "tool_use":
                            raw_json = "".join(info["json_parts"])
                            # Never raises; the two flags it returns tell
                            # the session what the body was missing. See
                            # `safe_parse_tool_input`.
                            parsed_input, parse_error, repaired = safe_parse_tool_input(raw_json)
                            tool_calls.append(ensure_replayable_tool_call(
                                ToolCall(
                                    id=info["id"], name=info["name"], input=parsed_input,
                                    parse_error=parse_error, repaired=repaired,
                                )
                            ))
                            # Gated on whether a Start was emitted, and on the
                            # ORIGINAL id rather than the minted one — an End
                            # with no Start is a worse event stream than neither.
                            if info.get("started"):
                                yield StreamToolUseEnd(id=info["id"])
                        elif info.get("type") == "server_tool_use":
                            raw_json = "".join(info["json_parts"])
                            search_input = safe_parse_tool_input(raw_json)[0] if raw_json else info["input"]
                            web_sources.query(info["id"], field_of(search_input, "query"))

                    elif event.type == "message_delta":
                        stop_reason = event.delta.stop_reason
                        delta_usage = getattr(event, "usage", None)
                        # Compatible Messages endpoints may publish input and cache counts
                        # only in the final delta. Do not erase a known start count with
                        # the placeholder zero used by endpoints reporting output only.
                        usage_seen = usage_seen or delta_usage is not None
                        delta_input = getattr(delta_usage, "input_tokens", None)
                        if valid_count(delta_input) and (delta_input or not input_known):
                            input_tokens = delta_input
                            input_known = True
                        cache_read_tokens = _usage_count(delta_usage, "cache_read_input_tokens") or cache_read_tokens
                        cache_creation_tokens = _usage_count(delta_usage, "cache_creation_input_tokens") or cache_creation_tokens
                        if valid_count(getattr(delta_usage, "output_tokens", None)):
                            output_tokens = delta_usage.output_tokens
                            final_usage = input_known and stop_reason is not None
                        web_search_requests = max(web_search_requests, _usage_count(
                            getattr(delta_usage, "server_tool_use", None), "web_search_requests",
                        ))
                        reasoning_tokens = max(reasoning_tokens, _usage_count(delta_usage, "reasoning_tokens"))
        except anthropic.BadRequestError as exc:
            _raise_for_bad_request(exc)
            raise
        except anthropic.APIStatusError as exc:
            _raise_for_status_error(exc, model=model)
        except (anthropic.APIConnectionError, STREAM_DROP_ERROR) as exc:
            # A connection error here is retryable. If it dropped mid-stream
            # (after the 200), the SDK never retried it → the session must back
            # off and retry. If it failed during request establishment, the SDK
            # already retried → fail fast (no second budget on top). (ENG-673)
            raise TransientProviderError(
                "Lost the connection to Anthropic mid-response — try again in a moment."
                if stream_started
                else "Could not reach Anthropic — check your connection or try again in a moment.",
                provider="Anthropic", code="connection_error",
                session_backoff=stream_started, model=model,
            ) from exc
        finally:
            usage = Usage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                final_usage=final_usage,
                # Cached tokens still fill the context window.
                context_pressure=compute_context_pressure(
                    model, (input_tokens or 0) + cache_read_tokens + cache_creation_tokens
                ),
                cache_read_tokens=cache_read_tokens,
                cache_creation_tokens=cache_creation_tokens,
            )
            usage.web_search_requests = web_search_requests
            usage.reasoning_tokens = reasoning_tokens
            usage.finish(started, reply_id=reply_id)
            # Billed from message_start on, so a stream that then fails or that its
            # consumer closes still writes its line.
            if stream_started:
                self.log_usage(model=model, usage=usage, served_model=served_model, diagnostic=usage_seen)

        # Missing stop_reason is a genuine truncation only when the stream
        # produced NOTHING. A content/tool-bearing stream that lacks it is almost
        # always a provider that doesn't report one — treating THAT as truncated
        # would discard a complete, good answer, so we log and pass it through.
        # Only the truly-empty case is transient (fail-fast). (ENG-673)
        if stop_reason is None:
            if content_text or tool_calls:
                logger.warning("Anthropic stream ended with no stop_reason but produced output — "
                               "passing through")
            else:
                logger.warning("Anthropic stream ended empty with no stop_reason — treating as truncated")
                # Deliberate carve-out (ENG-673): this branch fires ONLY when the
                # stream produced NOTHING (a content-bearing stream with no
                # stop_reason passes through above). An empty-from-start 200 is a
                # weak incident signal and a strong broken/misconfigured-endpoint
                # signal, so it fails fast rather than looping the 30s budget on an
                # endpoint that never emits. Genuine mid-incident silence surfaces
                # instead as a connection drop / read timeout / SSE error event —
                # all of which DO back off (session_backoff=True) above.
                raise TransientProviderError(
                    "Anthropic ended the response early — try again in a moment.",
                    provider="Anthropic", code="truncated_stream",
                    session_backoff=False, model=model,
                )

        cited = web_sources.finish()
        if cited is not None:
            yield cited

        yield StreamComplete(
            response=LLMResponse(
                content=content_text,
                tool_calls=tool_calls,
                usage=usage,
                stop_reason=stop_reason,
                model=served_model,
            )
        )
