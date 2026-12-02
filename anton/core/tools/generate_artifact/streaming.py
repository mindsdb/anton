"""Streamed model calls for the artifact pipeline: draining and drop retry."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from anton.core.llm.provider import is_stream_drop

if TYPE_CHECKING:
    from anton.core.llm.provider import LLMResponse

logger = logging.getLogger(__name__)


async def _drain_stream(events, on_text=None) -> "LLMResponse":
    """Consume a `plan_stream()`/`code_stream()` iterator and return the final
    assembled response; hand the live text to ``on_text`` when given.

    The live text is every text delta plus the decoded `content` of each
    `write_file` call as its arguments stream in, with a newline before each
    call's first character so a preamble and the file, or two files, never
    share a line. `GenState.peek_for` feeds it to the live tail in the spinner
    footer (`progress.LivePeek`), so a minute-long write is not a frozen screen.

    Tool arguments stream where the provider supports it (Anthropic with
    `eager_input_streaming`, OpenAI natively); a provider that sends a tool
    call in one piece shows no tail for it. A connection that does drop
    mid-stream is what `_call_with_stream_retry` below is for.
    """
    from anton.core.llm.provider import (
        StreamComplete,
        StreamTextDelta,
        StreamToolUseDelta,
        StreamToolUseStart,
    )

    from .content_stream import ContentArgDecoder

    result = None
    decoders: dict[str, ContentArgDecoder] = {}
    started: set[str] = set()
    async for event in events:
        if isinstance(event, StreamComplete):
            result = event.response
        elif on_text is None:
            continue
        elif isinstance(event, StreamTextDelta) and event.text:
            on_text(event.text)
        elif isinstance(event, StreamToolUseStart) and event.name == "write_file":
            decoders[event.id] = ContentArgDecoder()
        elif isinstance(event, StreamToolUseDelta) and event.id in decoders:
            # The tail is cosmetic and this drain is the only way the round
            # gets its response, so a failure here drops that call's tail only.
            try:
                text = decoders[event.id].feed(event.json_delta)
                if text:
                    if event.id not in started:
                        started.add(event.id)
                        text = "\n" + text
                    on_text(text)
            except Exception:
                logger.debug("generate_artifact: live tail of %s dropped", event.id, exc_info=True)
                decoders.pop(event.id, None)
    if result is None:
        raise RuntimeError("LLM stream ended without a StreamComplete event")
    return result


# Floor for the halved retry budget — below this a chunk is too small to make
# progress and the round is wasted either way.
_RETRY_BUDGET_FLOOR = 2048


async def _call_with_stream_retry(
    llm_call,
    *,
    system: str,
    messages: list[dict],
    tools: list[dict] | None,
    max_tokens: int | None,
    default_cap: int | None,
    on_text=None,
) -> tuple["LLMResponse", int | None]:
    """One LLM round, retried once if the connection dies mid-stream.

    Returns the response and the budget it actually ran on — the caller needs
    the latter to judge truncation, and the retry deliberately does not run on
    the same budget as the first try.

    Retrying with IDENTICAL parameters would mostly reproduce the failure: the
    drop is a race between how long the generation stays silent (see
    `_drain_stream`) and the proxy's idle timeout, and neither changes on a
    re-run. So the retry halves the budget, which halves the silence. If the
    shorter budget truncates instead, that is a strictly better outcome — the
    loop already recovers from truncation by asking for a smaller chunk, while
    a dropped connection would otherwise end the whole generation.

    Nothing has been executed when a drop happens: tool calls run only after
    the stream is fully drained, so a retry cannot double-apply a write.
    """
    budget = max_tokens
    try:
        return await _drain_stream(
            llm_call(system=system, messages=messages, tools=tools, max_tokens=budget),
            on_text,
        ), budget
    except Exception as exc:
        if not is_stream_drop(exc):
            raise
        effective = budget or default_cap
        retry_budget = max(_RETRY_BUDGET_FLOOR, effective // 2) if effective else None
        logger.warning(
            "generate_artifact: stream dropped mid-generation; retrying once "
            "with a halved output budget (%s -> %s)", effective, retry_budget,
        )
    return await _drain_stream(
        llm_call(system=system, messages=messages, tools=tools, max_tokens=retry_budget),
        on_text,
    ), retry_budget
