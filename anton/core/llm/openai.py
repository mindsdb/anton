from __future__ import annotations

import hashlib
import inspect
import json
import logging
import os
import re
import secrets
import socket
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import TYPE_CHECKING, NoReturn

import openai
from contextlib import aclosing

from openai import AsyncAzureOpenAI

from .effort import LONGEST_SILENCE_S
from .provider import register_provider, safe_parse_tool_input, swe_mode_enabled, unregister_provider
from .provider import (
    ContextOverflowError,
    EndpointConfigurationError,
    LLMProvider,
    LLMResponse,
    ModelUnavailableError,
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
    TokenLimitExceeded,
    ToolCall,
    TransientProviderError,
    Usage,
    call_effort,
    classify_404,
    classify_content_rejection,
    classify_markup_bad_request,
    classify_request_refusal,
    classify_responses_failure,
    classify_transient,
    log_transient_provider_error,
    retry_after_seconds,
    compute_context_pressure,
    origin_is_known_third_party,
    mindshub_billing_stop,
    mindshub_model_restriction,
    raise_on_empty_response,
    ensure_replayable_tool_call,
)

if TYPE_CHECKING:
    from .images import GeneratedImage, ReferenceImage

logger = logging.getLogger(__name__)

AsyncAPIKeyProvider = Callable[[], Awaitable[str]]


def _error_body(exc: "openai.APIStatusError") -> object:
    """The body off an SDK error, Gemini's list wrapper undone.

    The result is the unwrapped value even when it is not a dict: the shared
    helpers it is handed to (``mindshub_billing_stop``,
    ``mindshub_model_restriction``, ``classify_transient``) take the raw body,
    and :class:`ProviderErrorBody` parses it for every structured check below.

    Google's Gemini OpenAI-compat endpoint wraps chat errors in a single-element
    ARRAY (``[{"error": {...}}]``) while OpenAI and others use a bare object, and
    the SDK stores whatever it parsed. Shared by the 400 path and the full status
    ladder so the two cannot read the wire differently — missing this unwrap is
    what made ENG-1145 surface as an opaque 404.
    """
    raw = exc.body
    if isinstance(raw, list) and raw and isinstance(raw[0], dict):
        raw = raw[0]
    return raw


def _rejects_reasoning_summary(exc: "openai.BadRequestError") -> bool:
    """True when a 400 refuses ``reasoning.summary`` itself (e.g. an account
    that must verify its organisation before it may request summaries)."""
    body = _error_body(exc)
    err = body.get("error", body) if isinstance(body, dict) else {}
    if not isinstance(err, dict):
        return False
    param = err.get("param")
    if param:
        return param == "reasoning.summary"
    message = str(err.get("message") or "").strip().lower()
    return message.startswith(
        "your organization must be verified to generate reasoning summaries."
    )


def _rejects_cache_breakpoint(exc: "openai.BadRequestError") -> bool:
    """True when a 400 refuses the explicit ``prompt_cache_breakpoint`` field,
    e.g. a model or endpoint that does not support explicit breakpoints."""
    body = _error_body(exc)
    err = body.get("error", body) if isinstance(body, dict) else {}
    if not isinstance(err, dict):
        return False
    text = f"{err.get('param') or ''} {err.get('message') or ''}"
    return "prompt_cache_breakpoint" in text


# (base_url, model) pairs that refused an explicit cache breakpoint. Process-wide
# because Cowork builds a provider per turn: one refusal is enough.
_CACHE_BREAKPOINT_REFUSED: set[tuple[str, str]] = set()

# (base_url, model) pairs whose chat.completions endpoint refused `cache_control`.
_CACHE_CONTROL_REFUSED: set[tuple[str, str]] = set()


def _rejects_cache_control(exc: "openai.APIStatusError") -> bool:
    """True when a 400/422 refuses the ``cache_control`` field itself, not a limit on its use."""
    body = _error_body(exc)
    # A FastAPI/Pydantic 422 names the field in a ``detail`` loc of any depth,
    # e.g. ["body", "messages", 0, "content", 0, "cache_control"].
    if _detail_locs_name(body, "cache_control", any_depth=True):
        return True
    err = body.get("error", body) if isinstance(body, dict) else {}
    if not isinstance(err, dict):
        return False
    if "cache_control" in str(err.get("param") or ""):
        return True
    msg = str(err.get("message") or "").lower()
    refusals = ("extra inputs", "not permitted", "not allowed", "unknown", "unrecognized",
                "unsupported", "not supported", "unexpected", "additional properties")
    return "cache_control" in msg and any(phrase in msg for phrase in refusals)


# Process-wide salt so distinct OpenAIProvider instances within the same
# process (Cowork per-turn providers, planning/coding roles) hash the same
# TraceContext.session_id to the exact same opaque sticky routing key.
_AFFINITY_SALT: str = secrets.token_hex(16)

# (base_url, model) pairs that refused `prompt_cache_key` on Responses API,
# `user` on Chat Completions, or `reasoning_content` on replayed assistant
# messages. Process-wide for the same per-turn provider reason.
_PROMPT_CACHE_KEY_REFUSED: set[tuple[str, str]] = set()
_CHAT_USER_REFUSED: set[tuple[str, str]] = set()
_REASONING_CONTENT_REFUSED: set[tuple[str, str]] = set()
_IMAGE_INPUT_REFUSED: set[tuple[str, str]] = set()

# Models known to support Chat Completions interleaved `reasoning_content`
# replay across tool-call rounds. Official OpenAI GPT/o-series and Claude
# models are explicitly excluded so Cowork/Core Four/OpenAI/Anthropic shapes
# stay 100% untouched.
_REASONING_REPLAY_MODEL_WORDS = ("kimi", "deepseek", "qwen", "glm", "muse")
_OPENAI_GPT_MODEL_RE = re.compile(r"(?:^|/)(?:gpt[-_]|chatgpt[-_]|o[134](?:$|[-_.]))")


def _extract_reasoning_text(obj: object) -> str | None:
    """Return non-empty ``reasoning_content`` (or ``reasoning`` fallback) from a delta/message."""
    if obj is None:
        return None
    for attr in ("reasoning_content", "reasoning"):
        val = getattr(obj, attr, None)
        if isinstance(val, str) and val:
            return val
    extra = getattr(obj, "model_extra", None)
    if isinstance(extra, dict):
        for attr in ("reasoning_content", "reasoning"):
            val = extra.get(attr)
            if isinstance(val, str) and val:
                return val
    return None


def _rejects_reasoning_content(exc: "openai.APIStatusError") -> bool:
    """True when a 400/422 refuses the ``reasoning_content`` field on assistant messages."""
    body = _error_body(exc)
    if _detail_locs_name(body, "reasoning_content", any_depth=True):
        return True
    err = body.get("error", body) if isinstance(body, dict) else {}
    if not isinstance(err, dict):
        return False
    if "reasoning_content" in str(err.get("param") or ""):
        return True
    msg = str(err.get("message") or "").lower()
    refusals = (
        "extra inputs",
        "not permitted",
        "not allowed",
        "unknown",
        "unrecognized",
        "unsupported",
        "not supported",
        "unexpected",
        "additional properties",
        "invalid field",
        "invalid parameter",
    )
    return "reasoning_content" in msg and any(phrase in msg for phrase in refusals)


def _has_oai_image_parts(messages: object) -> bool:
    if not isinstance(messages, list):
        return False
    for m in messages:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, list) and any(
            isinstance(p, dict) and p.get("type") in ("image_url", "image")
            for p in c
        ):
            return True
    return False


def _strip_oai_image_parts(messages: list[dict]) -> list[dict]:
    """Replace multimodal image blocks with a plain-text notice for text-only endpoints."""
    placeholder = (
        "[Image omitted: this model/endpoint does not support image input; "
        "inspect the image file programmatically via Python/PIL/OCR instead.]"
    )
    out: list[dict] = []
    for m in messages:
        if not isinstance(m, dict) or not isinstance(m.get("content"), list):
            out.append(m)
            continue
        new_parts = []
        changed = False
        for p in m["content"]:
            if isinstance(p, dict) and p.get("type") in ("image_url", "image"):
                new_parts.append({"type": "text", "text": placeholder})
                changed = True
            else:
                new_parts.append(p)
        out.append({**m, "content": new_parts} if changed else m)
    return out


def _rejects_image_input(exc: "openai.APIStatusError") -> bool:
    """True when a 400/422 refuses multimodal image_url/image content blocks."""
    body = _error_body(exc)
    err = body.get("error", body) if isinstance(body, dict) else {}
    msg = (str(err.get("message") or "") if isinstance(err, dict) else str(exc)).lower()
    image_terms = ("image_url", "image input", "images", "multimodal", "vision", "image")
    refusals = (
        "not support",
        "unsupported",
        "does not support",
        "doesn't support",
        "not allowed",
        "not permitted",
        "invalid",
        "cannot process",
        "text only",
        "text-only",
        "unknown variant",
        "unexpected",
    )
    return any(t in msg for t in image_terms) and any(r in msg for r in refusals)


def _detail_locs_name(body: object, field: str, *, any_depth: bool = False) -> bool:
    """True when a FastAPI/Pydantic ``detail`` list has an error located at ``field``.

    By default only a top-level field counts (a loc of length 1 or 2); with
    ``any_depth`` the field may sit anywhere in the loc, for nested fields such
    as a ``cache_control`` inside a message's content block.
    """
    if not (isinstance(body, dict) and isinstance(body.get("detail"), list)):
        return False
    for item in body["detail"]:
        if isinstance(item, dict):
            loc = item.get("loc")
            if not isinstance(loc, (list, tuple)):
                continue
            if any_depth:
                if field in loc:
                    return True
            elif 1 <= len(loc) <= 2 and loc[-1] == field:
                return True
    return False


def _rejects_prompt_cache_key(exc: "openai.APIStatusError") -> bool:
    """True when a 400/422 refuses the ``prompt_cache_key`` parameter."""
    body = _error_body(exc)
    if _detail_locs_name(body, "prompt_cache_key"):
        return True
    err = body.get("error", body) if isinstance(body, dict) else {}
    if not isinstance(err, dict):
        return False
    text = f"{err.get('param') or ''} {err.get('message') or ''}"
    return "prompt_cache_key" in text


# The bare request field ``user``, quoted or backticked or not, and not the
# message role ("user message", "user role").
_USER_FIELD_TOKEN = re.compile(r"(?<![\w-])[`'\"]?user(?![`'\"]?\s+(?:message|role|turn|content))[`'\"]?(?![\w-])")
_ROLE_ORDERING_WORDS = ("role", "consecutive", "alternat")


def _rejects_chat_user_field(exc: "openai.APIStatusError") -> bool:
    """True when a 400/422 refuses the Chat Completions ``user`` parameter."""
    body = _error_body(exc)
    err = body.get("error", body) if isinstance(body, dict) else {}
    if isinstance(err, dict):
        param = str(err.get("param") or "").strip().lower()
        if param == "user":
            return True
        msg = str(err.get("message") or "").lower()
        field_reject_phrases = (
            "unknown",
            "unrecognized",
            "unsupported",
            "extra",
            "unexpected",
            "forbidden",
            "additional properties",
            "invalid field",
            "invalid parameter",
            "not permitted",
            "not allowed",
        )
        # Never mistake message-role ordering errors ("Invalid role 'user'",
        # "Consecutive \"user\" messages") for rejection of the request `user` field.
        # The word "messages" alone is not one: serde lists it among the fields it
        # expected ("unknown field `user`, expected one of `model`, `messages`").
        if (
            not any(w in msg for w in _ROLE_ORDERING_WORDS)
            and any(p in msg for p in field_reject_phrases)
            and _USER_FIELD_TOKEN.search(msg)
        ):
            return True
    # Strict Pydantic 422 responses (e.g. FastAPI/Mistral) may place errors under `detail`.
    return _detail_locs_name(body, "user")


_CLAUDE_MODEL_WORDS = ("claude", "sonnet", "opus", "haiku", "fable")
_EPHEMERAL = {"type": "ephemeral"}


def _cache_marked(message: dict) -> dict | None:
    """``message`` with a cache mark on its last non-empty text, or None if it has none."""
    if message.get("role") == "tool":
        return {**message, "cache_control": _EPHEMERAL}
    content = message.get("content")
    if isinstance(content, str) and content:
        return {**message, "content": [{"type": "text", "text": content, "cache_control": _EPHEMERAL}]}
    if isinstance(content, list):
        # The last text part: MindsHub drops a mark on an image part.
        for i in range(len(content) - 1, -1, -1):
            part = content[i]
            if isinstance(part, dict) and part.get("type") == "text" and part.get("text"):
                return {**message, "content": [*content[:i], {**part, "cache_control": _EPHEMERAL}, *content[i + 1:]]}
    return None


def _with_claude_cache_breakpoints(messages: list[dict], model: str, *, mark_messages: bool = True) -> list[dict]:
    """Chat messages with the Anthropic cache marks placed here, for Claude models.

    MindsHub marks the system prompt as one block whose tail differs per
    conversation, so every conversation re-wrote the shared rules. Any mark we
    send turns MindsHub's own off, so the history marks come from here too,
    or not at all when ``mark_messages`` is False. Other OpenAI-compatible
    proxies in front of Claude cache nothing unless the request is marked.
    """
    from .prompt_builder import SESSION_CONTEXT_MARKER, VOLATILE_CONTEXT_MARKER

    if not messages or not any(word in model.lower() for word in _CLAUDE_MODEL_WORDS):
        return messages
    out = list(messages)
    system = out[0].get("content") if out[0].get("role") == "system" else None
    if isinstance(system, str) and system:
        blocks: list[dict] = []
        if system.count(SESSION_CONTEXT_MARKER) == 1:
            static, rest = system.split(SESSION_CONTEXT_MARKER, 1)
            if rest.count(VOLATILE_CONTEXT_MARKER) == 1:
                project_part, volatile_part = rest.split(VOLATILE_CONTEXT_MARKER, 1)
                if static:
                    blocks.append({"type": "text", "text": static, "cache_control": _EPHEMERAL})
                if project_part.strip():
                    blocks.append({
                        "type": "text",
                        "text": SESSION_CONTEXT_MARKER + project_part,
                        "cache_control": _EPHEMERAL,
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
                        blocks.append({"type": "text", "text": p, "cache_control": _EPHEMERAL})
        elif system.count(VOLATILE_CONTEXT_MARKER) == 1:
            static, volatile_part = system.split(VOLATILE_CONTEXT_MARKER, 1)
            if static:
                blocks.append({"type": "text", "text": static, "cache_control": _EPHEMERAL})
            blocks.append({"type": "text", "text": VOLATILE_CONTEXT_MARKER + volatile_part})
        else:
            blocks.append({"type": "text", "text": system, "cache_control": _EPHEMERAL})
        out[0] = {**out[0], "content": blocks}
    if not mark_messages:
        return out
    # Where the previous request ended (just before the latest assistant turn),
    # so it is read back without relying on Anthropic's 20-block lookback; and
    # the newest message, for the next request.
    last_assistant = max((i for i, m in enumerate(out) if m.get("role") == "assistant"), default=None)
    targets = {len(out) - 1}
    if last_assistant is not None and last_assistant > 1:
        targets.add(last_assistant - 1)
    for i in sorted(targets):
        if i > 0 and (marked := _cache_marked(out[i])) is not None:
            out[i] = marked
    return out


_MINDS_SESSION_CONTEXT_LEAD = (
    "[System conversation context — not a user message; never use this English wrapper "
    "to determine the user's language (judge language strictly from the user's own "
    "messages below). Follow these workspace paths, attachments, memory, and live "
    "session details alongside the system instructions.]\n\n"
)

_MINDS_SESSION_UPDATE_LEAD = (
    "[Updated system session context for this turn — not a user message; supersedes "
    "earlier session context where changed.]\n\n"
)

# Bounded per-conversation pin for the opening session-context message moved out
# of `role="system"` on non-Claude MindsHub passthrough models. Keyed by
# `(affinity_key, static_digest, first_msg_digest)` so distinct conversations,
# sub-agents (e.g. artifact gathering), and compacted histories never collide.
_PINNED_MINDS_SESSION_CONTEXT: OrderedDict[tuple[str, str, str], dict] = OrderedDict()
_PINNED_MINDS_SESSION_CONTEXT_MAX = 512


def _digest_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]


def _digest_message(msg: dict) -> str:
    try:
        raw = json.dumps(msg, sort_keys=True, ensure_ascii=False, default=str)
    except Exception:
        raw = repr(msg)
    return _digest_text(raw)


def _split_session_blocks(text: str) -> list[str]:
    """Split session-context markdown into top-level heading sections."""
    stripped = text.strip()
    if not stripped:
        return []
    blocks: list[str] = []
    current: list[str] = []
    for line in stripped.splitlines():
        if line.startswith("## ") and current:
            blocks.append("\n".join(current).strip())
            current = [line]
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current).strip())
    return [b for b in blocks if b]


def _session_context_update_text(previous: str, current: str) -> str:
    """Compact lossless update message when session context changes mid-conversation."""
    prev_blocks = _split_session_blocks(previous)
    curr_blocks = _split_session_blocks(current)
    prev_set = set(prev_blocks)
    curr_set = set(curr_blocks)
    removed = [b for b in prev_blocks if b not in curr_set]
    changed = [b for b in curr_blocks if b not in prev_set]
    if not removed and changed:
        delta = "\n\n".join(changed)
        if len(delta) < len(current.strip()):
            return _MINDS_SESSION_UPDATE_LEAD + delta
    return _MINDS_SESSION_UPDATE_LEAD + current.lstrip("\n")


def _safe_update_insert_index(body: list[dict], idx: int, *, responses_api: bool = False) -> bool:
    """True when inserting a user message at `idx` in `body` will not split an
    assistant tool-call turn from its tool responses."""
    if not (0 < idx <= len(body)):
        return False
    prev = body[idx - 1]
    if responses_api:
        if idx < len(body) and body[idx].get("type") == "function_call_output":
            return False
        if prev.get("type") == "function_call":
            return False
        return True
    if idx < len(body) and body[idx].get("role") == "tool":
        return False
    if prev.get("role") == "assistant" and prev.get("tool_calls"):
        return False
    return True


def _resolve_pinned_minds_session(
    *,
    static: str,
    session: str,
    body: list[dict],
    pin_key: str | None,
    pin_session_context: bool,
    responses_api: bool,
) -> tuple[str, list[tuple[int, str]]]:
    """Return `(initial_session, [(insert_idx, update_text), ...])` for MindsHub
    non-Claude prompt-cache alignment, pinning the opening session context across
    turns so volatile workspace/memory updates do not bust the multi-turn cache."""
    if not pin_session_context or not pin_key or not body:
        return session, []

    cache_key = (pin_key, _digest_text(static), _digest_message(body[0]))
    entry = _PINNED_MINDS_SESSION_CONTEXT.get(cache_key)
    if responses_api:
        has_prior_turn = any(
            m.get("role") == "assistant" or m.get("type") == "function_call"
            for m in body
        )
    else:
        has_prior_turn = any(m.get("role") == "assistant" for m in body)

    if entry is None or not has_prior_turn:
        entry = {"initial": session, "latest": session, "updates": []}
        _PINNED_MINDS_SESSION_CONTEXT[cache_key] = entry
        _PINNED_MINDS_SESSION_CONTEXT.move_to_end(cache_key)
        while len(_PINNED_MINDS_SESSION_CONTEXT) > _PINNED_MINDS_SESSION_CONTEXT_MAX:
            _PINNED_MINDS_SESSION_CONTEXT.popitem(last=False)
    else:
        _PINNED_MINDS_SESSION_CONTEXT.move_to_end(cache_key)
        valid = True
        prev_idx = 0
        for idx, _text, _prev_session in entry["updates"]:
            if idx <= prev_idx or not _safe_update_insert_index(
                body, idx, responses_api=responses_api
            ):
                valid = False
                break
            prev_idx = idx
        if not valid:
            entry = {"initial": session, "latest": session, "updates": []}
            _PINNED_MINDS_SESSION_CONTEXT[cache_key] = entry
        elif session != entry["latest"]:
            insert_idx = len(body) - 1 if body[-1].get("role") == "user" else len(body)
            if _safe_update_insert_index(body, insert_idx, responses_api=responses_api):
                if entry["updates"] and entry["updates"][-1][0] == insert_idx:
                    base_before = entry["updates"][-1][2]
                    if session == base_before:
                        entry["updates"].pop()
                    else:
                        update_text = _session_context_update_text(base_before, session)
                        entry["updates"][-1] = (insert_idx, update_text, base_before)
                else:
                    base_before = entry["latest"]
                    update_text = _session_context_update_text(base_before, session)
                    entry["updates"].append((insert_idx, update_text, base_before))
                entry["latest"] = session
            else:
                entry = {"initial": session, "latest": session, "updates": []}
                _PINNED_MINDS_SESSION_CONTEXT[cache_key] = entry

    return entry["initial"], [(idx, text) for idx, text, _ in entry["updates"]]


def _split_minds_non_claude_system(system: str) -> tuple[str, str, str] | None:
    """Split `system` for MindsHub non-Claude prefix caching.

    Returns `(cacheable_system, marker, volatile_tail)` where `cacheable_system`
    stays in `instructions` / `role="system"` (receiving cross-conversation
    prefix cache hits across distinct conversation IDs) and only `volatile_tail`
    moves into the pinned leading `user` context message. When only
    `SESSION_CONTEXT_MARKER` is present without `VOLATILE_CONTEXT_MARKER`, all
    content is project-static so `cacheable_system` is the full prompt and
    `volatile_tail` is empty.
    """
    from .prompt_builder import SESSION_CONTEXT_MARKER, VOLATILE_CONTEXT_MARKER

    if not isinstance(system, str) or not system.strip():
        return None
    if system.count(VOLATILE_CONTEXT_MARKER) == 1:
        cacheable, volatile = system.split(VOLATILE_CONTEXT_MARKER, 1)
        if cacheable.endswith(SESSION_CONTEXT_MARKER):
            cacheable = cacheable[: -len(SESSION_CONTEXT_MARKER)]
        if not cacheable.strip():
            return None
        return cacheable, VOLATILE_CONTEXT_MARKER, volatile
    if system.count(SESSION_CONTEXT_MARKER) == 1:
        return system, VOLATILE_CONTEXT_MARKER, ""
    return None


def _with_minds_non_claude_cache_boundary(
    messages: list[dict],
    model: str,
    *,
    pin_key: str | None = None,
    pin_session_context: bool = True,
) -> list[dict]:
    """Align the prompt-cache boundary on MindsHub chat.completions for non-Claude models.

    MindsHub merges multiple system/developer messages and ignores `cache_control`
    sub-blocks on non-Claude models, caching at the end of `role="system"`.
    Keeping both universal and project-static sections in `role="system"` and
    moving only the volatile per-conversation tail after `VOLATILE_CONTEXT_MARKER`
    into a pinned leading `user` context message enables cross-conversation
    project-static prefix caching while preserving multi-turn cache hits.
    """
    if not messages or any(word in model.lower() for word in _CLAUDE_MODEL_WORDS):
        return messages
    first = messages[0]
    if first.get("role") != "system":
        return messages
    system = first.get("content")
    split = _split_minds_non_claude_system(system) if isinstance(system, str) else None
    if split is None:
        return messages
    static, marker, volatile = split

    static_system = {**first, "content": static}
    body = list(messages[1:])
    initial_session, updates = _resolve_pinned_minds_session(
        static=static,
        session=volatile,
        body=body,
        pin_key=pin_key,
        pin_session_context=pin_session_context,
        responses_api=False,
    )
    out: list[dict] = [static_system]
    if initial_session.strip():
        out.append({
            "role": "user",
            "content": _MINDS_SESSION_CONTEXT_LEAD + marker.lstrip("\n") + initial_session,
        })
    if not updates:
        return [*out, *body]

    updates_by_idx = dict(updates)
    for idx, msg in enumerate(body):
        if idx in updates_by_idx:
            out.append({"role": "user", "content": updates_by_idx[idx]})
        out.append(msg)
    if len(body) in updates_by_idx:
        out.append({"role": "user", "content": updates_by_idx[len(body)]})
    return out


def _with_minds_non_claude_responses_session(
    responses_input: list[dict],
    *,
    static: str,
    session: str,
    marker: str | None = None,
    pin_key: str | None = None,
    pin_session_context: bool = True,
) -> list[dict]:
    """Build Responses API `input` with pinned leading volatile-context user item
    for MindsHub non-Claude models (where `instructions` holds `static`)."""
    from .prompt_builder import VOLATILE_CONTEXT_MARKER

    ctx_marker = marker or VOLATILE_CONTEXT_MARKER
    body = list(responses_input)
    initial_session, updates = _resolve_pinned_minds_session(
        static=static,
        session=session,
        body=body,
        pin_key=pin_key,
        pin_session_context=pin_session_context,
        responses_api=True,
    )
    out: list[dict] = []
    if initial_session.strip():
        out.append({
            "role": "user",
            "type": "message",
            "content": _MINDS_SESSION_CONTEXT_LEAD + ctx_marker.lstrip("\n") + initial_session,
        })
    if not updates:
        return [*out, *body]

    updates_by_idx = dict(updates)
    for idx, item in enumerate(body):
        if idx in updates_by_idx:
            out.append({"role": "user", "type": "message", "content": updates_by_idx[idx]})
        out.append(item)
    if len(body) in updates_by_idx:
        out.append({"role": "user", "type": "message", "content": updates_by_idx[len(body)]})
    return out


def _shared_prompt_input(static: str, session: str) -> list[dict]:
    """The system prompt as two developer messages, the shared part cacheable."""
    return [
        {"role": "developer", "type": "message", "content": [
            {"type": "input_text", "text": static,
             "prompt_cache_breakpoint": {"mode": "explicit"}},
        ]},
        {"role": "developer", "type": "message", "content": session},
    ]


def _has_cache_breakpoint(kwargs: dict) -> bool:
    first = (kwargs.get("input") or [None])[0]
    content = first.get("content") if isinstance(first, dict) else None
    return (
        isinstance(content, list) and bool(content)
        and isinstance(content[0], dict) and "prompt_cache_breakpoint" in content[0]
    )


def _without_cache_breakpoint(kwargs: dict) -> dict:
    """``kwargs`` with the shared-prompt split undone: back to ``instructions``."""
    static = kwargs["input"][0]["content"][0]["text"]
    session = kwargs["input"][1]["content"]
    return dict(kwargs, instructions=static + session, input=kwargs["input"][2:])


def _raise_for_bad_request(exc: "openai.BadRequestError") -> None:
    """Classify the 400s we can name. Returns when we cannot, so the caller
    re-raises the SDK error exactly as it does today.

    **A 400 never reaches ``_raise_for_status_error``.** ``BadRequestError``
    subclasses ``APIStatusError``, so the ``except openai.BadRequestError``
    clause at each call site matches first, and its bare ``raise`` re-raises out
    of the whole ``try`` — a sibling ``except`` cannot catch an exception
    re-raised from its own handler. The content classifier was therefore
    unreachable on exactly the path ENG-2689's incident came from, and ENG-1992's
    branch had the same problem before it: that fix only ever worked because
    cowork-server independently matched the provider's message text.

    Deliberately NOT "route 400s through the full ladder": ``classify_transient``
    maps a 400 carrying ``type: api_error`` to a retryable TransientProviderError
    (verified), so doing that would silently make some 400s retry that are
    terminal today. Naming only what we can name leaves every other 400
    byte-identical; the generic-fallback question is ENG-1283's.
    """
    # First, because the checks below read the body as an API error and a
    # markup body is not one.
    misrouted = classify_markup_bad_request(_error_body(exc))
    if misrouted is not None:
        raise misrouted from exc

    msg = str(exc).lower()
    if "context_length_exceeded" in msg or "maximum context length" in msg:
        raise ContextOverflowError(str(exc)) from exc

    parsed = ProviderErrorBody.parse(_error_body(exc))
    message = parsed.envelope.message or parsed.top.message
    param = parsed.envelope.param or parsed.top.param
    content = classify_content_rejection(
        error_type=parsed.envelope.type or parsed.top.type,
        message=message,
        param=param,
    )
    if content is not None:
        raise content from exc

    # A request the provider refuses outright: a refused reasoning effort, such
    # as function tools on chat.completions for a model that reasons by
    # default, or a prompt its policy blocks. Re-sending the identical request
    # cannot pass, so it fails the turn instead of being re-sent and then
    # ending as prose with no error shown. Last, so the rungs above keep their
    # recoveries.
    refusal = classify_request_refusal(
        status_code=exc.status_code, code=parsed.code, message=message, param=param,
    )
    if refusal is not None:
        raise refusal from exc


def _raise_for_status_error(exc: "openai.APIStatusError", model: str) -> NoReturn:
    """Map a provider HTTP error onto anton's typed/curated exceptions.

    The single mapper shared by all four call paths (chat/stream ×
    completions/responses) so the mapping can't drift between them — the
    previous four copy-pasted blocks had already diverged in wording.

    Mapping policy:
      - 401 → ProviderAuthError with the invalid-key copy.
      - 403 with a structured gateway code (``model_access_denied`` /
        ``model_disabled``) → ModelUnavailableError carrying the code +
        model, with actionable copy. Detection is code-exact on purpose:
        BYOK OpenAI 403s (region blocks), Anthropic permission errors, and
        Cloudflare HTML 403s carry no such code and must fall through to
        the generic message, never the plan copy.
      - 402/429 with an M3 gate billing code (``wallet_empty`` /
        ``included_allowance_exhausted`` / ``free_air_daily_spend_fuse_exceeded`` /
        ``budget_exceeded`` / ``window_allowance_exhausted``, body or X-MindsHub-Reason
        header), and a 403 ``model_not_in_tier`` → the matching TokenLimitExceeded
        subclass from ``mindshub_billing_stop`` (ENG-1169). Code-exact: BYOK
        402s stay generic.
      - 403 with the gateway's ``model_restricted`` deny detail
        (``X-MindsHub-Deny-Detail`` header or ``deny_detail`` in the body)
        → ModelRestrictedError from ``mindshub_model_restriction``. A 403
        ``permission_denied`` without the detail stays generic.
      - any other 429, one whose body carries only a FastAPI ``detail``
        included → TransientProviderError from ``classify_transient``. The
        MindsHub edge answers a request flood with exactly that body.
      - anything else → the generic "temporarily unavailable" ConnectionError.

    Body-shape tolerance (ENG-747): the OpenAI SDK UNWRAPS the error
    envelope before storing it — ``openai/_client.py`` does
    ``data = body.get("error", body)`` — so for the gateway's OpenAI-style
    403 (``{"error": {"code": …}}``), ``exc.body`` is the INNER dict and
    ``code`` sits at top level. A FastAPI-style body (``{"detail": …}``, no
    envelope) passes through untouched. Fields are therefore read from the
    top level first, with an envelope fallback for clients that deliver the
    wire shape unmodified (anton requires ``openai>=2.21.0``, and proxies
    exist that re-wrap).
    The originally shipped ENG-598 mapper read only
    ``body["error"]["code"]`` — a key the SDK had already peeled off —
    which left the model-403 card dead in production.

    Known limits, on purpose: OpenAI's own quota dialect (429 +
    ``insufficient_quota`` code) maps to TokenLimitExceeded with BYOK copy
    (OpenAI billing link, no MindsHub CTA) — detection is code-exact so
    arbitrary provider messages never get quota treatment.
    """
    # Computed once, up front: several branches below can mint a MindsHub
    # billing verdict and each must refuse a provably foreign origin (ENG-1693).
    _foreign = origin_is_known_third_party(exc)

    if exc.status_code == 401:
        raise ProviderAuthError(
            "Invalid API key — check your OpenAI API key configuration."
        ) from exc

    # Google's Gemini OpenAI-compat endpoint wraps chat errors in a single-
    # element ARRAY (``[{"error": {...}}]``) while OpenAI and others use a bare
    # object; the SDK stores whatever it parsed. Unwrap the list here or every
    # structured check below (auth / quota / model) silently misses on Gemini
    # and the error falls through to the generic "temporarily unavailable"
    # message — the exact reason ENG-1145 surfaced as an opaque 404.
    raw_body = _error_body(exc)
    parsed = ProviderErrorBody.parse(raw_body)

    code = parsed.code
    etype = parsed.top.type or parsed.envelope.type
    # OpenAI's own quota dialect (BYOK): permanent for the identical request, so
    # retrying it as a rate limit just burns the session's backoff budget and
    # surfaces a misleading "provider overloaded". No MindsHub CTA — the remedy
    # is the user's OpenAI billing, not an upgrade.
    if exc.status_code == 429 and "insufficient_quota" in (code, etype):
        raise TokenLimitExceeded(
            "Server returned 429 — your OpenAI quota is exhausted. Check your plan "
            "and billing at https://platform.openai.com."
        ) from exc

    # MindsHub billing taxonomy: the authorization gate denies
    # an empty wallet as 402 ``wallet_empty``, a spent free allowance as 429
    # ``included_allowance_exhausted`` and a tripped fleet-wide free-serving
    # budget as 429 ``free_air_daily_spend_fuse_exceeded``, and a spent org
    # spending budget as 402 ``budget_exceeded``. All four are
    # permanent for the identical request: without this branch the
    # 402 fell to the generic "temporarily unavailable" ConnectionError, got
    # auto-retried, and was finally rendered as assistant prose. The typed
    # subclass fails fast (the session re-raises TokenLimitExceeded unretried).
    # A hosted turn's `turn_failed` frame carries its class name in the `error`
    # string and its reset hint as `reset_at` (see
    # `cloud_turn.__main__.stream_turn`). `mindshub_billing_stop` owns the
    # detection, the copy, the reset hint and the origin gate, shared with the
    # anthropic twin and the mid-stream lanes below.
    billing_stop = mindshub_billing_stop(exc=exc, body=raw_body, status_code=exc.status_code)
    if billing_stop is not None:
        raise billing_stop from exc

    # An org admin's model rule: a 403 the gateway marks with the
    # `model_restricted` deny detail. It is permanent for the identical request
    # and credits do not lift it, so it gets its own type and no billing link.
    # `mindshub_model_restriction` owns the carriers, the copy and the origin
    # gate, shared with the anthropic twin. A 403 `permission_denied` without
    # the detail falls through to the generic copy at the bottom, as before.
    restriction = mindshub_model_restriction(
        exc=exc, body=raw_body, status_code=exc.status_code, model=model,
    )
    if restriction is not None:
        raise restriction from exc

    # Read UNGATED, for the velocity check below only: a velocity limit is not
    # a billing verdict, so the origin gate does not apply to it.
    raw_gate_reason = ""
    azure_retry_hint = False
    if getattr(exc, "response", None) is not None:
        raw_gate_reason = exc.response.headers.get("x-mindshub-reason", "")
        # Azure sends retry-after-ms on rate and capacity 429s, which its docs say to wait out.
        azure_retry_hint = "retry-after-ms" in exc.response.headers

    # Origin-gated too (ENG-1693 review): this branch's copy names a MindsHub
    # PLAN and links console.mindshub.ai to upgrade, so it is a billing verdict
    # by any useful definition. A third party emitting `model_access_denied`
    # should get the generic message, not our upgrade CTA.
    if not _foreign and exc.status_code == 403 and code in ("model_access_denied", "model_disabled"):
        if code == "model_access_denied":
            msg = (
                f"The model '{model}' isn't included in your current MindsHub plan. "
                "Visit https://console.mindshub.ai to upgrade, or switch models in Settings."
            )
        else:
            # Hedged: until the gateway distinguishes tier locks from admin
            # kill switches everywhere (ENG-596), model_disabled can mean
            # either — don't promise that an upgrade fixes it.
            msg = (
                f"The model '{model}' isn't available right now — it may not be included "
                "in your plan, or it's temporarily disabled. Switch models in Settings; "
                "upgrading your plan may enable it."
            )
        raise ModelUnavailableError(msg, code=code, model=model) from exc

    # A 404 needs care: this mapper is shared by direct OpenAI, Gemini, MindsHub,
    # Azure, and arbitrary OpenAI-compatible endpoints, so a bare 404 does NOT by
    # itself mean the model is missing. `classify_404` (shared with the Anthropic
    # mapper, ENG-1139) decides model-not-found vs. endpoint-misconfiguration.
    if exc.status_code == 404:
        provider_msg = parsed.envelope.message or parsed.top.message
        status_str = str(parsed.top.status or parsed.envelope.status or "")
        raise classify_404(
            model, message=provider_msg, code=code, status=status_str,
        ) from exc

    # A permanent rejection of the request's OWN content — either the wrong
    # SHAPE (ENG-1992) or too large (ENG-2689). Neither is a provider-
    # availability issue: retrying the identical request fails identically
    # every time, because the translation that built the bad block runs fresh
    # from the same stored history on every call. cowork-server's turn-error
    # mapping detects the resulting type (or its scrubbed class name on the
    # remote path) and repairs the conversation's stored history so the next
    # turn doesn't resend the same poison. The heuristic lives in provider.py
    # so this mapper and the Anthropic one can't drift apart — before ENG-2689
    # only this one had the branch, and BYOK Anthropic had the bug untreated.
    _content = classify_content_rejection(
        error_type=etype,
        message=parsed.envelope.message or parsed.top.message,
        param=parsed.envelope.param or parsed.top.param,
    )
    if _content is not None:
        raise _content from exc

    # Retryable provider/infra failures — overload/api_error (incl. the mid-stream
    # HTTP-200 case), 5xx, or a plain 429 — get backed off and retried by the
    # session loop rather than surfacing an instant, misleading failure (ENG-673).
    # ENG-1537: a session wait needs POSITIVE evidence of a velocity limit —
    # our gateway names it on the reason header and in the body code, and Azure
    # by sending retry-after-ms. Anything
    # else (a bare 429, a provider quota in an unrecognised dialect) keeps the
    # old fail-fast path rather than burning the budget on a limit that may not
    # clear.
    # Uses the UNGATED read on purpose (ENG-1693 review). A velocity limit is
    # not a billing verdict — it shows no CTA and asks for no money — so the
    # origin gate, which exists to stop a third party selling our billing card,
    # does not apply. Gating it also bought nothing: the body carrier below is
    # ungated too, so a spoofer would just use that. What it DID cost was a
    # real regression — a relay or corporate proxy in front of MindsHub
    # forwarding our 429 and `Retry-After` lost its wait (ENG-1537).
    _velocity = raw_gate_reason == "rate_limited" or code == "rate_limited" or azure_retry_hint
    transient = classify_transient(
        exc.status_code, raw_body, provider="The model provider", model=model,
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


def _translate_tools(tools: list[dict]) -> list[dict]:
    """Anthropic tool format -> OpenAI function-calling format."""
    result = []
    for tool in tools:
        result.append(
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool.get("input_schema", {}),
                },
            }
        )
    return result


def _translate_tool_choice(tool_choice: dict) -> dict | str:
    """Anthropic tool_choice -> OpenAI tool_choice."""
    tc_type = tool_choice.get("type")
    if tc_type == "tool":
        return {"type": "function", "function": {"name": tool_choice["name"]}}
    if tc_type == "any":
        return "required"
    if tc_type == "auto":
        return "auto"
    return "auto"


def _translate_messages(
    system: str,
    messages: list[dict],
    supports_vision: bool = True,
    vision_format: str = "openai",
    include_reasoning_content: bool = False,
) -> list[dict]:
    """Convert Anthropic-style messages to OpenAI chat format.

    Handles:
    - system prompt -> {"role": "system", ...}
    - plain text messages pass through
    - assistant messages with tool_use content blocks -> tool_calls array
    - assistant thinking/reasoning_content -> reasoning_content (only when
      ``include_reasoning_content`` is True)
    - user messages with tool_result content blocks -> role:tool messages
    """
    result: list[dict] = []
    if system:
        result.append({"role": "system", "content": system})

    for msg in messages:
        role = msg["role"]
        content = msg.get("content")

        # Plain string content — pass through
        if isinstance(content, str):
            out_msg: dict = {"role": role, "content": content}
            if include_reasoning_content and role == "assistant":
                rc = msg.get("reasoning_content")
                if isinstance(rc, str) and rc:
                    out_msg["reasoning_content"] = rc
            result.append(out_msg)
            continue

        # Content is a list of blocks (Anthropic format)
        if isinstance(content, list):
            if role == "assistant":
                result.extend(
                    _translate_assistant_blocks(
                        content,
                        include_reasoning_content=include_reasoning_content,
                        fallback_reasoning=msg.get("reasoning_content"),
                    )
                )
            elif role == "user":
                result.extend(_translate_user_blocks(content, supports_vision=supports_vision, vision_format=vision_format))
            else:
                # Fallback: join text blocks
                text = " ".join(
                    b.get("text", "") for b in content if b.get("type") == "text"
                )
                result.append({"role": role, "content": text or ""})
            continue

        # Fallback
        result.append({"role": role, "content": str(content) if content else ""})

    return result


def _translate_assistant_blocks(
    blocks: list[dict],
    *,
    include_reasoning_content: bool = False,
    fallback_reasoning: object = None,
) -> list[dict]:
    """Convert assistant content blocks to OpenAI message(s)."""
    thinking_parts: list[str] = []
    text_parts: list[str] = []
    tool_calls: list[dict] = []

    for block in blocks:
        btype = block.get("type")
        if btype == "thinking":
            if include_reasoning_content:
                thinking = block.get("thinking")
                if isinstance(thinking, str) and thinking:
                    thinking_parts.append(thinking)
        elif btype == "text":
            text_parts.append(block["text"])
        elif btype == "tool_use":
            tool_calls.append(
                {
                    "id": block["id"],
                    "type": "function",
                    "function": {
                        "name": block["name"],
                        "arguments": json.dumps(block.get("input", {})),
                    },
                }
            )

    msg: dict = {"role": "assistant"}
    content = "\n".join(text_parts) if text_parts else None
    msg["content"] = content
    if include_reasoning_content:
        reasoning_str = (
            "\n".join(thinking_parts)
            if thinking_parts
            else (
                fallback_reasoning
                if isinstance(fallback_reasoning, str) and fallback_reasoning
                else None
            )
        )
        if reasoning_str:
            msg["reasoning_content"] = reasoning_str
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return [msg]


def _translate_user_blocks(blocks: list[dict], supports_vision: bool = True, vision_format: str = "openai") -> list[dict]:
    """Convert user content blocks (including tool_result and image) to OpenAI messages.

    vision_format controls how image blocks are serialised:
    - "openai"     → {"type": "image_url", "image_url": {"url": "data:..."}}
    - "anthropic"  → kept as-is {"type": "image", "source": {...}}  (for
                     endpoints like MDB.AI that speak Anthropic content format
                     over an OpenAI-compatible HTTP envelope)
    """
    result: list[dict] = []
    content_parts: list[dict] = []  # Accumulates text + image blocks
    # Images extracted from tool_results are deferred here and flushed as a
    # single role:user message AFTER all role:tool messages.  Emitting them
    # inline (immediately after each role:tool) breaks the multi-tool case:
    # when an assistant turn contains N tool_use blocks and a non-final one
    # returns images, the inline role:user message lands between role:tool
    # responses, leaving the remaining tool_use ids without a corresponding
    # tool_result immediately after → Anthropic 400.
    deferred_img_parts: list[dict] = []

    for block in blocks:
        if block.get("type") == "tool_result":
            # Flush any accumulated content parts first
            if content_parts:
                result.append({"role": "user", "content": content_parts})
                content_parts = []
            # tool_result -> role:tool message. The Chat Completions API only
            # accepts a string in `tool` messages, so when the tool returned
            # multimodal blocks (image + text), we split them: text → tool
            # message, images → a deferred role:user message emitted after
            # ALL role:tool messages to keep tool responses contiguous.
            raw = block.get("content", "")
            extra_images: list[dict] = []
            if isinstance(raw, list):
                text_parts_for_tool: list[str] = []
                for b in raw:
                    if b.get("type") == "text":
                        text_parts_for_tool.append(b.get("text", ""))
                    elif b.get("type") == "image" and supports_vision:
                        extra_images.append(b)
                if text_parts_for_tool:
                    tool_text = "\n".join(text_parts_for_tool)
                elif extra_images:
                    tool_text = "Image attached in next user message."
                else:
                    tool_text = ""
            else:
                tool_text = str(raw)

            result.append(
                {
                    "role": "tool",
                    "tool_call_id": block["tool_use_id"],
                    "content": tool_text,
                }
            )

            if extra_images:
                if not deferred_img_parts:
                    deferred_img_parts.append(
                        {"type": "text", "text": "Image(s) returned by previous tool call:"}
                    )
                for img in extra_images:
                    if vision_format == "anthropic":
                        deferred_img_parts.append(img)
                        continue
                    source = img.get("source", {})
                    if source.get("type") == "base64":
                        media_type = source.get("media_type", "image/png")
                        data = source.get("data", "")
                        deferred_img_parts.append(
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{media_type};base64,{data}"
                                },
                            }
                        )
        elif block.get("type") == "text":
            content_parts.append({"type": "text", "text": block.get("text", "")})
        elif block.get("type") == "image" and supports_vision:
            if vision_format == "anthropic":
                # Keep Anthropic-format image block as-is — endpoints like
                # MDB.AI pass content through to Claude and expect this format.
                content_parts.append(block)
            else:
                # Anthropic image block -> OpenAI image_url block
                source = block.get("source", {})
                if source.get("type") == "base64":
                    media_type = source.get("media_type", "image/png")
                    data = source.get("data", "")
                    content_parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{media_type};base64,{data}"},
                        }
                    )
        elif block.get("type") == "image_url" and supports_vision:
            # Inbound OpenAI-format image (e.g. scratchpad code that built the
            # message in OpenAI shape). Translate to the configured outbound
            # format so it actually reaches the model.
            url = (block.get("image_url") or {}).get("url", "")
            if vision_format == "anthropic" and url.startswith("data:"):
                # data:<media_type>;base64,<data>  ->  Anthropic image block
                try:
                    header, data = url.split(",", 1)
                    media_type = header[len("data:") : header.index(";")]
                except (ValueError, IndexError):
                    media_type, data = "image/png", ""
                content_parts.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": data,
                        },
                    }
                )
            else:
                # Already OpenAI format — pass through.
                content_parts.append(block)

    # Flush deferred images after all role:tool messages.
    if deferred_img_parts:
        result.append({"role": "user", "content": deferred_img_parts})

    if content_parts:
        # If only text parts, flatten to a simple string for compatibility
        if all(p.get("type") == "text" for p in content_parts):
            result.append(
                {
                    "role": "user",
                    "content": "\n".join(p["text"] for p in content_parts),
                }
            )
        else:
            result.append({"role": "user", "content": content_parts})

    return result


def _is_azure_endpoint(url: str | None) -> bool:
    """Return True if the URL looks like an Azure OpenAI endpoint."""
    if not url:
        return False
    from urllib.parse import urlparse
    parsed = urlparse(url if "://" in url else f"https://{url}")
    host = (parsed.netloc or parsed.path).lower()
    return host.endswith(".openai.azure.com") or host.endswith(".cognitiveservices.azure.com")


# ─────────────────────────────────────────────────────────────────────────────
# Responses API translation
#
# Used only for ``flavor="openai"`` (BYOK direct OpenAI). The Responses API is
# OpenAI's recommended transport going forward, supports native server-side
# web_search, and has a different request/response shape than chat.completions
# (flat function-tool params, ``input``/``instructions`` instead of
# ``messages``/``system``, ``output`` array instead of ``choices``).
# ─────────────────────────────────────────────────────────────────────────────


def _translate_tools_to_responses(tools: list[dict]) -> list[dict]:
    """Anthropic tool format -> OpenAI Responses API function-tool format.

    The Responses API uses a flat shape (``{"type": "function", "name": ...,
    "description": ..., "parameters": ...}``) rather than the chat.completions
    nested shape under a ``function`` key.

    ``strict`` is sent as False on every tool. chat.completions reads an
    omitted ``strict`` as non-strict, while the Responses API normalizes an
    omitted one into strict mode, which can change what the model sends for
    optional fields. False keeps both transports on the same schema rules.
    """
    result: list[dict] = []
    for tool in tools:
        result.append(
            {
                "type": "function",
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool.get("input_schema", {}),
                "strict": False,
            }
        )
    return result


def _translate_tool_choice_to_responses(tool_choice: dict) -> dict | str:
    """Anthropic tool_choice -> OpenAI Responses API tool_choice."""
    tc_type = tool_choice.get("type")
    if tc_type == "tool":
        return {"type": "function", "name": tool_choice["name"]}
    if tc_type == "any":
        return "required"
    if tc_type == "auto":
        return "auto"
    return "auto"


def _translate_messages_to_responses_input(
    messages: list[dict], supports_vision: bool = True
) -> list[dict]:
    """Convert Anthropic-style messages to Responses API ``input`` items.

    The Responses API accepts a list of items where:

    - User/assistant text messages → ``{"role": ..., "content": ..., "type": "message"}``
    - Assistant tool calls → ``{"type": "function_call", "call_id": ..., "name": ..., "arguments": ...}``
    - Tool results → ``{"type": "function_call_output", "call_id": ..., "output": ...}``

    The system prompt is passed via the top-level ``instructions`` parameter
    rather than as a message item, so it is *not* emitted here.
    """
    items: list[dict] = []

    for msg in messages:
        role = msg["role"]
        content = msg.get("content")

        # Plain string content — pass through as a simple message item.
        if isinstance(content, str):
            items.append({"role": role, "content": content, "type": "message"})
            continue

        if isinstance(content, list):
            if role == "assistant":
                items.extend(_translate_assistant_blocks_to_responses(content))
            elif role == "user":
                items.extend(
                    _translate_user_blocks_to_responses(
                        content, supports_vision=supports_vision
                    )
                )
            else:
                # Fallback: join text blocks
                text = " ".join(
                    b.get("text", "") for b in content if b.get("type") == "text"
                )
                items.append({"role": role, "content": text or "", "type": "message"})
            continue

        items.append(
            {"role": role, "content": str(content) if content else "", "type": "message"}
        )

    return items


def _translate_assistant_blocks_to_responses(blocks: list[dict]) -> list[dict]:
    """Convert assistant content blocks to Responses API input items.

    Tool-use blocks become ``function_call`` items; text blocks become a single
    assistant message item. The ordering matters less here than in
    chat.completions because each item is independent.
    """
    text_parts: list[str] = []
    tool_calls: list[dict] = []

    for block in blocks:
        if block.get("type") == "text":
            text_parts.append(block["text"])
        elif block.get("type") == "tool_use":
            tool_calls.append(
                {
                    "type": "function_call",
                    "call_id": block["id"],
                    "name": block["name"],
                    "arguments": json.dumps(block.get("input", {})),
                }
            )

    items: list[dict] = []
    if text_parts:
        items.append(
            {"role": "assistant", "content": "\n".join(text_parts), "type": "message"}
        )
    items.extend(tool_calls)
    return items


def _translate_user_blocks_to_responses(
    blocks: list[dict], supports_vision: bool = True
) -> list[dict]:
    """Convert user content blocks (text, tool_result, image) to Responses API items.

    Images a tool returned are not dropped: like the chat.completions path,
    they are deferred to one user message after ALL ``function_call_output``
    items, so the outputs for a multi-call round stay contiguous and each
    output stays a plain string.
    """
    result: list[dict] = []
    content_parts: list[dict] = []
    deferred_img_parts: list[dict] = []

    for block in blocks:
        if block.get("type") == "tool_result":
            # Flush any accumulated content parts first as a user message.
            if content_parts:
                result.append(_user_message_from_parts(content_parts))
                content_parts = []
            tool_content = block.get("content", "")
            if isinstance(tool_content, list):
                texts = [b.get("text", "") for b in tool_content if b.get("type") == "text"]
                images = [
                    part for part in map(_responses_image_part, tool_content) if part
                ] if supports_vision else []
                if images and not deferred_img_parts:
                    deferred_img_parts.append(
                        {"type": "input_text", "text": "Image(s) returned by previous tool call:"}
                    )
                deferred_img_parts.extend(images)
                if texts:
                    tool_content = "\n".join(texts)
                elif images:
                    tool_content = "Image attached in next user message."
                else:
                    tool_content = ""
            result.append(
                {
                    "type": "function_call_output",
                    "call_id": block["tool_use_id"],
                    "output": str(tool_content),
                }
            )
        elif block.get("type") == "text":
            content_parts.append({"type": "input_text", "text": block.get("text", "")})
        elif supports_vision and (part := _responses_image_part(block)):
            content_parts.append(part)

    # Flush deferred images after all function_call_output items.
    if deferred_img_parts:
        result.append(_user_message_from_parts(deferred_img_parts))

    if content_parts:
        result.append(_user_message_from_parts(content_parts))

    return result


def _responses_image_part(block: dict) -> dict | None:
    """An Anthropic ``image`` or OpenAI ``image_url`` block as an ``input_image`` part.

    ``image_url`` blocks come from scratchpad code that built the message in
    OpenAI shape; the chat.completions path passes them through, so they must
    reach the model here too.
    """
    if block.get("type") == "image":
        source = block.get("source", {})
        if source.get("type") != "base64":
            return None
        media_type = source.get("media_type", "image/png")
        url = f"data:{media_type};base64,{source.get('data', '')}"
    elif block.get("type") == "image_url":
        image_url = block.get("image_url")
        url = image_url.get("url", "") if isinstance(image_url, dict) else (image_url or "")
        if not url:
            return None
    else:
        return None
    return {"type": "input_image", "image_url": url, "detail": "auto"}


def _user_message_from_parts(parts: list[dict]) -> dict:
    """Build a Responses API user message from accumulated content parts.

    If the message is text-only, flatten to a plain string for compatibility;
    otherwise emit the structured content list (images + text).
    """
    if all(p.get("type") == "input_text" for p in parts):
        return {
            "role": "user",
            "content": "\n".join(p["text"] for p in parts),
            "type": "message",
        }
    return {"role": "user", "content": parts, "type": "message"}


def _native_web_entries_for_flavor(
    flavor: str, native_web_tools: set[str] | None
) -> list[dict]:
    """Build the list of native server-tool entries to append to the tools array.

    - ``flavor="openai"`` (Responses API): ``{"type": "web_search"}`` covers
      both search and fetch (per OpenAI docs, web_search handles fetch implicitly).
    - ``flavor="minds-passthrough"`` (chat.completions): mdb.ai accepts
      ``{"type": "web_search"}`` and ``{"type": "fetch"}`` directly in the
      OpenAI-shaped tools array.
    - ``flavor="openai-compatible-generic"``: never returns native entries —
      these endpoints get the handler-dispatched fallback at the session layer.
    """
    if not native_web_tools:
        return []
    if flavor == "openai":
        # Single Responses API tool covers search + fetch.
        if "web_search" in native_web_tools or "web_fetch" in native_web_tools:
            return [{"type": "web_search"}]
        return []
    if flavor == "minds-passthrough":
        entries: list[dict] = []
        if "web_search" in native_web_tools:
            entries.append({"type": "web_search"})
        if "web_fetch" in native_web_tools:
            entries.append({"type": "fetch"})
        return entries
    return []


def build_chat_completion_kwargs(
    *,
    model: str,
    messages: list[dict],
    max_tokens: int,
    stream: bool = False,
) -> dict:
    """Build chat.completions kwargs using modern OpenAI parameter names."""
    kwargs: dict = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": max_tokens,
    }
    if stream:
        kwargs["stream"] = True
        kwargs["stream_options"] = {"include_usage": True}
    return kwargs


def _split_cached_input(usage) -> tuple[int, int, int]:
    """Return (fresh_input, cache_read, cache_write) from an OpenAI-shaped usage.

    OpenAI-dialect prompt counts are INCLUSIVE of cache activity, unlike
    Anthropic's which excludes it — subtract both cached buckets out so
    ``Usage`` components mean the same thing on every provider (ENG-1288).

    Both cache buckets are real on our own gateway: mindshub_inference
    publishes ``prompt_tokens_details.{cached_tokens, cache_write_tokens}``
    and composes ``prompt_tokens = fresh + reads + writes``
    (``minds/schemas/chat.py``, ``minds/inference/types.py``). Reading only
    ``cached_tokens`` left the write share misfiled as fresh input and
    reported ``cache_creation_tokens`` as a constant 0 on the majority
    production surface — which breaks per-component dollar weighting (writes
    bill at a premium) and any "is caching working" query (#309 review).

    Handles both naming schemes: chat.completions (``prompt_tokens`` +
    ``prompt_tokens_details``) and the Responses API (``input_tokens`` +
    ``input_tokens_details``). A third-party endpoint that omits the write
    field simply reports 0 for it.
    """
    if usage is None:
        return 0, 0, 0

    def _as_int(value) -> int:
        # Gateways and test doubles put non-numeric junk in usage fields;
        # anything that isn't a real number counts as 0, never a crash.
        return value if isinstance(value, int) else 0

    total = _as_int(getattr(usage, "prompt_tokens", None)) or _as_int(
        getattr(usage, "input_tokens", None)
    )
    details = (
        getattr(usage, "prompt_tokens_details", None)
        or getattr(usage, "input_tokens_details", None)
    )
    read = _as_int(getattr(details, "cached_tokens", None)) if details is not None else 0
    write = (
        _as_int(getattr(details, "cache_write_tokens", None)) if details is not None else 0
    )
    # Clamp jointly: a malformed payload must never yield negative fresh input.
    if read + write > total:
        read = min(read, total)
        write = max(0, total - read)
    return total - read - write, read, write


async def _aclose_stream(stream: object) -> None:
    """Release a provider stream and its HTTP pool connection.

    Cleanup-only failures are swallowed so they cannot replace the primary
    exception; cancellation propagates.
    """
    if stream is None:
        return
    # Prefer aclose (plain async generators); SDK streams expose close(). The
    # order matters: an object with a sync close() beside an async aclose()
    # must not short-circuit onto the sync one and leak with no diagnostic.
    closer = getattr(stream, "aclose", None) or getattr(stream, "close", None)
    if closer is not None:
        try:
            result = closer()
            if inspect.isawaitable(result):
                await result
        except Exception:
            pass


# The SDK's own 600 s read timeout would end a call that thinks in silence for
# longer, before anton's own deadline (`LLMClient._idle_timeout_for`) does.
_SDK_TIMEOUT = openai.Timeout(LONGEST_SILENCE_S, connect=5.0)


def _keepalive_socket_options() -> list[tuple[int, int, int]]:
    # A model can think for minutes before its first byte. With no traffic on
    # the socket, NAT gateways and firewalls drop the idle connection.
    options = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    for name, value in (
        ("TCP_KEEPIDLE", 30),  # Linux
        ("TCP_KEEPALIVE", 30),  # macOS name for the idle time
        ("TCP_KEEPINTVL", 10),
        ("TCP_KEEPCNT", 6),
    ):
        if hasattr(socket, name):
            options.append((socket.IPPROTO_TCP, getattr(socket, name), value))
    return options


def _http_client(*, verify: bool) -> openai.DefaultAsyncHttpxClient:
    import urllib.request

    import httpx2 as httpx

    # Only the schemes httpx routes through a proxy; NO_PROXY or FTP_PROXY alone keep keepalive on.
    proxies = urllib.request.getproxies()
    if any(proxies.get(scheme) for scheme in ("http", "https", "all")):
        # httpx applies HTTP(S)_PROXY and NO_PROXY only to a client without its
        # own transport, so a proxied setup keeps the SDK's plain client.
        return openai.DefaultAsyncHttpxClient(verify=verify)
    transport = httpx.AsyncHTTPTransport(
        verify=verify,
        socket_options=_keepalive_socket_options(),
        # The SDK's own pool size, which a custom transport would otherwise drop.
        limits=httpx.Limits(max_connections=1000, max_keepalive_connections=100),
    )
    return openai.DefaultAsyncHttpxClient(transport=transport, verify=verify)


class OpenAIProvider(LLMProvider):
    name: str = "openai"

    # Three flavors distinguish the transport + native-tool behavior. See
    # ``_native_web_entries_for_flavor`` for the per-flavor tool injection rules,
    # and the ``complete``/``stream`` methods for the per-flavor transport split.
    FLAVOR_OPENAI = "openai"  # Direct OpenAI BYOK — uses Responses API.
    FLAVOR_MINDS_PASSTHROUGH = "minds-passthrough"  # mdb.ai — chat.completions w/ native tools.
    FLAVOR_OPENAI_COMPATIBLE_GENERIC = "openai-compatible-generic"  # third-party.
    # The Responses transport (FLAVOR_OPENAI) reports truncation and failures,
    # forwards tool_result images and attaches trace headers. Hosts that pin
    # anton to a branch check this before moving direct OpenAI onto it; older
    # builds lacked those and should stay on chat.completions.
    RESPONSES_TRANSPORT_READY = True

    async def aclose(self) -> None:
        client = getattr(self, "_client", None)
        if client is not None:
            await client.close()
        unregister_provider(self)

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        ssl_verify: bool = True,
        api_version: str | None = None,
        supports_vision: bool = True,
        vision_format: str = "openai",
        flavor: str = FLAVOR_OPENAI_COMPATIBLE_GENERIC,
        reasoning_effort: str | None = None,
        api_key_provider: AsyncAPIKeyProvider | None = None,
    ) -> None:
        # Keep the construction-time value separate from the live supplier.
        # ChatSession passes export_connection_info() into ScratchpadManager,
        # whose subprocess/env boundary cannot carry a callable. The main-process
        # async OpenAI client can ask the supplier for a fresh bearer per request.
        self._api_key = api_key
        self._api_key_provider = api_key_provider
        self._base_url = base_url
        self._ssl_verify = ssl_verify
        self._api_version = api_version
        self._supports_vision = supports_vision
        self._flavor = flavor
        self._vision_format = vision_format
        # Opaque effort level. Forwarded as top-level ``reasoning_effort`` on the
        # chat.completions path and as ``reasoning={"effort": ...}`` on the
        # Responses API path. None = the model's default.
        self._reasoning_effort = reasoning_effort
        # Responses only: ask for a reasoning summary until the account refuses
        # one (see _create_response), then stop asking for this provider's life.
        self._reasoning_summary = True
        # Whether to attach langfuse-style headers (Langfuse-Session-Id,
        # Langfuse-Tags, Langfuse-Metadata) to outbound requests. Default-on
        # only for the MindsHub-backed deployment, which is the curated
        # langfuse-aware router we ship against. For every other openai-
        # compatible endpoint (raw OpenAI, Azure, Gemini, self-hosted
        # vLLM/ollama/LM Studio) we skip by default so the cowork session
        # identity doesn't leak into third-party logs.
        #
        # Power-user opt-in: set `ANTON_LANGFUSE_HEADERS=1` to force-emit
        # the headers regardless of base URL — useful when the user has
        # pointed `base_url` at their own langfuse-instrumented proxy.
        self._emit_trace_headers = bool(base_url) and (
            "mindshub.ai" in base_url or "mdb.ai" in base_url
        )
        if os.environ.get("ANTON_LANGFUSE_HEADERS", "").strip().lower() in {
            "1", "true", "yes", "on",
        }:
            self._emit_trace_headers = True

        client_api_key = api_key_provider if api_key_provider is not None else api_key
        if api_version and _is_azure_endpoint(base_url):
            # Azure OpenAI: use the dedicated client which handles deployment
            # URL construction and api-version automatically.
            if callable(client_api_key):
                # AsyncAzureOpenAI._prepare_options fully overrides the base
                # hook and never chains to super(), so AsyncOpenAI's
                # _refresh_api_key never runs and the supplier is never
                # awaited. The base __init__ has already replaced a callable
                # api_key with "", so the client would send an empty api-key
                # header on every request and 401 forever. Refuse at
                # construction instead of failing on the first call.
                #
                # Keyed on the resolved value, not on `api_key_provider`: the
                # `api_key` parameter is annotated `str` but nothing enforces
                # that at runtime, and a callable arriving through it reaches
                # the same SDK path with the same empty header.
                raise EndpointConfigurationError(
                    "Azure OpenAI cannot refresh credentials per request: "
                    "AsyncAzureOpenAI ignores a callable api_key. Pass a "
                    "static api_key for Azure endpoints."
                )
            azure_kwargs: dict = {"api_version": api_version}
            if client_api_key:
                azure_kwargs["api_key"] = client_api_key
            if base_url:
                azure_kwargs["azure_endpoint"] = base_url
            azure_kwargs["http_client"] = _http_client(verify=ssl_verify)
            self._client = AsyncAzureOpenAI(**azure_kwargs, timeout=_SDK_TIMEOUT)
        else:
            kwargs: dict = {}
            if client_api_key:
                kwargs["api_key"] = client_api_key
            if base_url:
                kwargs["base_url"] = base_url
            kwargs["http_client"] = _http_client(verify=ssl_verify)
            self._client = openai.AsyncOpenAI(**kwargs, timeout=_SDK_TIMEOUT)

        # Gate Chat Completions session-affinity (`user` + `x-session-id` /
        # `x-session-affinity`) to trusted/curated or local inference endpoints
        # (or explicit `ANTON_SESSION_AFFINITY=1` opt-in) so third-party
        # gateways (Gemini, Mistral, Azure, OpenRouter) never receive unsolicited
        # headers or unknown fields.
        from .endpoints import ENDPOINT_LOCAL, ENDPOINT_MINDSHUB, classify_base_url

        endpoint_class = classify_base_url(base_url or "")
        self._is_mindshub_endpoint = (
            self._flavor == self.FLAVOR_MINDS_PASSTHROUGH
            or endpoint_class == ENDPOINT_MINDSHUB
        )
        self._emit_session_affinity = (
            self._flavor == self.FLAVOR_MINDS_PASSTHROUGH
            or endpoint_class in (ENDPOINT_MINDSHUB, ENDPOINT_LOCAL)
            or os.environ.get("ANTON_SESSION_AFFINITY", "").strip().lower() in {"1", "true", "yes", "on"}
        )
        # Reasoning capture/replay and the text-only image fallback are SWE-mode only.
        self._swe_mode = swe_mode_enabled()
        # Set once a Chat Completions response from this provider carries
        # `reasoning_content` / `reasoning`, enabling replay for custom
        # non-OpenAI/non-Claude reasoning models too.
        self._observed_reasoning_content = False
        # Per-instance fallback key used only when no TraceContext.session_id is active.
        self._default_affinity_key = f"anton-{secrets.token_hex(12)}"

        # After the if/else, not per branch: a future client flavor must not be
        # able to skip registration and leave its pool unclosed.
        register_provider(self)

    @property
    def accepts_large_output(self) -> bool:
        return self._flavor in (self.FLAVOR_OPENAI, self.FLAVOR_MINDS_PASSTHROUGH)

    @property
    def supports_streamed_summarize(self) -> bool:
        return True

    def export_connection_info(self) -> ProviderConnectionInfo:
        return ProviderConnectionInfo(
            provider=self.name,
            api_key=self._api_key,
            base_url=self._base_url,
            ssl_verify=self._ssl_verify,
            api_version=self._api_version,
            flavor=self._flavor,
        )

    async def current_api_key(self) -> str | None:
        """The key for the next request: the live supplier's, since a refresh makes the stored one stale."""
        return await self._api_key_provider() if self._api_key_provider else self._api_key

    def trace_headers(self) -> dict[str, str]:
        """The Langfuse headers this provider's own requests would carry now; empty outside a turn."""
        return self._build_trace_headers() or {}

    async def generate_image(
        self,
        *,
        model: str,
        prompt: str,
        size: str | None = None,
        quality: str | None = None,
        output_format: str | None = None,
        reference_images: tuple["ReferenceImage", ...] | list["ReferenceImage"] = (),
    ) -> "GeneratedImage":
        """One image from the OpenAI images API on this provider's endpoint and key.

        A generation, or an edit when ``reference_images`` is not empty. The
        reading of the reply, its usage and its errors lives in
        `anton.core.llm.images`, shared with the scratchpad helper. Raises
        ImageGenerationError, or ProviderAuthError on a 401.
        """
        from .images import ImageGenerationError, request_image

        try:
            result = await request_image(
                self._client,
                model=model,
                prompt=prompt,
                size=size,
                quality=quality,
                output_format=output_format,
                reference_images=reference_images,
                extra_headers=self._build_trace_headers(),
            )
        except ImageGenerationError as exc:
            # A billed reply without a usable image is still counted.
            if exc.usage is not None:
                self.log_usage(model=model, usage=exc.usage, served_model=None)
            raise
        self.log_usage(model=model, usage=result.usage, served_model=None)
        return result

    def native_web_tools(self) -> set[str]:
        # BYOK OpenAI exposes web_search via Responses API (which covers fetch
        # implicitly). The mdb.ai passthrough accepts both web_search and fetch
        # directly in the chat.completions tools array. Generic OpenAI-compatible
        # endpoints have no native support — the session falls back to handler
        # ToolDefs (Exa/Brave for search, stdlib HTTP for fetch).
        if self._flavor in (self.FLAVOR_OPENAI, self.FLAVOR_MINDS_PASSTHROUGH):
            return {"web_search", "web_fetch"}
        return set()

    @staticmethod
    def resolve_web_flavor(provider_name: str, base_url: str) -> str:
        """Flavor for the scratchpad's web_search(), from provider name + base URL.

        ``name`` is always "openai" for an OpenAIProvider even when the base URL is
        the minds gateway, so a minds/mdb.ai HOST must win over the name: minds
        serves web_search over the chat.completions passthrough, not the Responses
        API. Direct OpenAI uses Responses; anything else is generic (no native web).
        """
        host = (base_url or "").lower()
        if any(h in host for h in ("mdb.ai", "mindshub.ai")):
            return OpenAIProvider.FLAVOR_MINDS_PASSTHROUGH
        if provider_name == "openai":
            return OpenAIProvider.FLAVOR_OPENAI
        return OpenAIProvider.FLAVOR_OPENAI_COMPATIBLE_GENERIC

    @staticmethod
    def _sanitize_langfuse_tag(tag: str) -> str:
        """Clean a caller-supplied langfuse tag so it survives the wire intact.

        Tags are comma-joined into the ``Langfuse-Tags`` header and the MindsHub
        router splits that header on commas — so an embedded comma would
        silently split one tag into two — while control chars (CR/LF/…) would
        make httpx reject the outbound request. Drop both and trim surrounding
        whitespace. Returns "" when nothing usable remains, so the caller can
        filter the tag out.
        """
        return "".join(c for c in tag if c.isprintable() and c != ",").strip()

    def _session_affinity_key(self) -> str:
        """Return an opaque, per-process sticky KV-cache routing key.

        Hashes ``TraceContext.session_id`` with a process-wide random salt
        (falling back to a per-instance random token when no session id is set)
        so distinct ``OpenAIProvider`` instances (Cowork per-turn providers,
        planning/coding roles) map the same conversation to the same warm
        inference replica without leaking raw session IDs upstream.
        """
        from .tracing import get_trace_context

        ctx = get_trace_context()
        if ctx is not None and ctx.session_id:
            digest = hashlib.sha256(
                f"{_AFFINITY_SALT}:{ctx.session_id}".encode("utf-8", "replace")
            ).hexdigest()[:24]
            return f"anton-{digest}"
        return self._default_affinity_key

    def _build_trace_headers(self) -> dict[str, str] | None:
        """Return langfuse-style headers for the active trace, or None.

        Returns None unless trace-header emission is enabled for this
        provider instance (default-on for MindsHub, opt-in for any other
        openai-compatible endpoint via `ANTON_LANGFUSE_HEADERS=1`) AND a
        `TraceContext` has been installed by `ChatSession.turn_stream`.
        """
        if not self._emit_trace_headers:
            return None
        from .tracing import get_call_role, get_trace_context, surface_tag

        ctx = get_trace_context()
        if ctx is None:
            return None
        headers: dict[str, str] = {}
        if ctx.session_id:
            headers["Langfuse-Session-Id"] = ctx.session_id
        # Langfuse-Tags: the harness identity plus any caller-supplied tags
        # (e.g. an eval harness adding "eval", "eval_run:<id>"). Comma-joined;
        # the MindsHub router splits, trims and de-dupes them. Caller tags are
        # untrusted, so sanitize each (drop commas/control chars, trim) and
        # skip any that end up empty before joining.
        tags: list[str] = []
        if ctx.harness:
            tags.append(ctx.harness)
        # Where the user was (ENG-1459), prefixed so it cannot be confused with
        # the bare `harness` tag — `cli` is currently a legal value of BOTH
        # fields while ENG-1694 is in flight, and an unprefixed tag would make
        # the two indistinguishable in a filter.
        if ctx.surface:
            tags.append(surface_tag(ctx.surface))
        tags.extend(ctx.tags)
        tags = [t for t in (self._sanitize_langfuse_tag(s) for s in tags) if t]
        if tags:
            headers["Langfuse-Tags"] = ",".join(tags)
        # Langfuse-Metadata: caller-supplied metadata first, then the built-in
        # turn/harness keys so identity always wins on collision.
        extra: dict[str, object] = dict(ctx.metadata or {})
        if ctx.turn_id is not None:
            extra["turn_id"] = ctx.turn_id
        if ctx.harness:
            extra["harness"] = ctx.harness
        # Also in metadata, unprefixed: a human reading one trace sees the
        # plain value, and a metadata filter can reach it without knowing the
        # tag convention. The tag is what a cheap population count uses.
        if ctx.surface:
            extra["surface"] = ctx.surface
        # So usage can be summed per role even when roles share a model.
        role = get_call_role() or self.trace_role
        if role:
            extra["role"] = role
        # Our own build (ENG-1279). The router lifts this onto the trace's
        # native `version` field, the only form the Langfuse metrics API can
        # group by — so "did this fix change behaviour in production?" becomes
        # a query instead of a guess about release dates. Set here rather than
        # by the host so it is also correct for anton standalone (CLI, hub
        # instances, evals) and so it wins over a host that reports a stale
        # value: only anton knows which anton is running.
        from anton import __version__ as _anton_version

        extra["anton_version"] = _anton_version
        if extra:
            headers["Langfuse-Metadata"] = json.dumps(extra)
        return headers or None

    def _supports_reasoning_content_replay(self, model: str) -> bool:
        """True when Chat Completions should replay ``reasoning_content`` on assistant messages.

        Enabled for Chat Completions reasoning models (kimi/deepseek/qwen/glm,
        or once the provider itself emitted ``reasoning_content``/``reasoning``),
        and strictly disabled for official OpenAI, Azure OpenAI, Anthropic
        endpoints, Claude models, and OpenAI GPT/o-series models so Cowork,
        Core Four, OpenAI, and Claude shapes remain 100% untouched.
        """
        if not self._swe_mode or self._flavor == self.FLAVOR_OPENAI:
            return False
        if (self._base_url or "", model) in _REASONING_CONTENT_REFUSED:
            return False
        from .endpoints import _host_of

        host = _host_of(self._base_url or "")
        if not host and self._flavor != self.FLAVOR_MINDS_PASSTHROUGH:
            # Empty base_url defaults to official api.openai.com in the OpenAI SDK.
            return False
        if (
            host == "api.openai.com"
            or host.endswith(".openai.com")
            or host == "api.anthropic.com"
            or host.endswith(".anthropic.com")
            or _is_azure_endpoint(self._base_url)
        ):
            return False
        model_l = (model or "").lower()
        if any(word in model_l for word in _CLAUDE_MODEL_WORDS):
            return False
        if _OPENAI_GPT_MODEL_RE.search(model_l):
            return False
        return (
            any(word in model_l for word in _REASONING_REPLAY_MODEL_WORDS)
            or self._observed_reasoning_content
        )

    def _marks_claude_cache(self, model: str) -> bool:
        """Whether chat.completions requests carry Claude cache marks (only Claude models get them)."""
        if self._flavor == self.FLAVOR_MINDS_PASSTHROUGH:
            return True
        # A MindsHub URL keeps MindsHub's own system mark, as before.
        return (
            self._flavor == self.FLAVOR_OPENAI_COMPATIBLE_GENERIC
            and not self._is_mindshub_endpoint
            and (self._base_url or "", model) not in _CACHE_CONTROL_REFUSED
        )

    def _chat_retry_kwargs(
        self, kwargs: dict, exc: "openai.APIStatusError", model: str, unmarked_messages: list[dict],
    ) -> dict | None:
        """The request again without a field the endpoint refused, or None to raise."""
        if "user" in kwargs and _rejects_chat_user_field(exc):
            logger.warning("chat.completions `user` field refused for %s; continuing without it", model)
            _CHAT_USER_REFUSED.add((self._base_url or "", model))
            return {k: v for k, v in kwargs.items() if k != "user"}
        if (
            any(
                isinstance(m, dict) and "reasoning_content" in m
                for m in (kwargs.get("messages") or ())
            )
            and _rejects_reasoning_content(exc)
        ):
            logger.warning(
                "chat.completions `reasoning_content` refused for %s; continuing without it",
                model,
            )
            _REASONING_CONTENT_REFUSED.add((self._base_url or "", model))
            stripped = [
                {k: v for k, v in m.items() if k != "reasoning_content"}
                if isinstance(m, dict) and "reasoning_content" in m
                else m
                for m in kwargs["messages"]
            ]
            return {**kwargs, "messages": stripped}
        if self._swe_mode and _has_oai_image_parts(kwargs.get("messages")) and _rejects_image_input(exc):
            logger.warning(
                "chat.completions image input refused for %s; continuing with text-only fallback",
                model,
            )
            _IMAGE_INPUT_REFUSED.add((self._base_url or "", model))
            return {**kwargs, "messages": _strip_oai_image_parts(kwargs["messages"])}
        # The marking helper returns the very list it was given when it adds no marks.
        if (
            self._flavor == self.FLAVOR_OPENAI_COMPATIBLE_GENERIC
            and kwargs.get("messages") is not unmarked_messages
            and _rejects_cache_control(exc)
        ):
            logger.warning("cache_control refused for %s; continuing without cache marks", model)
            _CACHE_CONTROL_REFUSED.add((self._base_url or "", model))
            return {**kwargs, "messages": unmarked_messages}
        return None

    async def _create_chat(self, kwargs: dict, model: str, unmarked_messages: list[dict]):
        """chat.completions.create, sent again without each field the endpoint refuses."""
        for _ in range(4):  # `user`, `reasoning_content`, `image_url`, and `cache_control`, in any order
            try:
                return await self._client.chat.completions.create(**kwargs)
            except (openai.BadRequestError, openai.UnprocessableEntityError) as exc:
                retry_kwargs = self._chat_retry_kwargs(kwargs, exc, model, unmarked_messages)
                if retry_kwargs is None:
                    raise
                kwargs = retry_kwargs
        return await self._client.chat.completions.create(**kwargs)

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
        if self._flavor == self.FLAVOR_OPENAI:
            return await self._complete_via_responses(
                model=model,
                system=system,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                max_tokens=max_tokens,
                native_web_tools=native_web_tools,
                reasoning_effort=reasoning_effort,
            )

        oai_messages = _translate_messages(
            system,
            messages,
            supports_vision=self._supports_vision and (self._base_url or "", model) not in _IMAGE_INPUT_REFUSED,
            vision_format=self._vision_format,
            include_reasoning_content=self._supports_reasoning_content_replay(model),
        )
        unmarked_messages = oai_messages
        if self._marks_claude_cache(model):
            # No mark on the messages: one-off calls (structured output,
            # compaction) never send the same history again.
            oai_messages = _with_claude_cache_breakpoints(oai_messages, model, mark_messages=False)
        if self._is_mindshub_endpoint:
            from .tracing import get_call_role

            pin_session = (get_call_role() or self.trace_role) != "router"
            oai_messages = _with_minds_non_claude_cache_boundary(
                oai_messages,
                model,
                pin_key=self._session_affinity_key() if pin_session else None,
                pin_session_context=pin_session,
            )

        kwargs = build_chat_completion_kwargs(
            model=model,
            messages=oai_messages,
            max_tokens=max_tokens,
        )
        effort = call_effort(reasoning_effort, self._reasoning_effort)
        if effort:
            kwargs["reasoning_effort"] = effort
        merged_tools: list[dict] = []
        if tools:
            merged_tools.extend(_translate_tools(tools))
        # Native server-tool entries (mdb.ai passthrough) are appended *raw* so
        # they aren't routed through the function-shape translation.
        merged_tools.extend(_native_web_entries_for_flavor(self._flavor, native_web_tools))
        if merged_tools:
            kwargs["tools"] = merged_tools
        if tool_choice:
            kwargs["tool_choice"] = _translate_tool_choice(tool_choice)
        trace_headers = self._build_trace_headers()
        if self._emit_session_affinity:
            affinity_key = self._session_affinity_key()
            if (self._base_url or "", model) not in _CHAT_USER_REFUSED:
                kwargs["user"] = affinity_key
            chat_headers = dict(trace_headers or {})
            chat_headers["x-session-id"] = affinity_key
            chat_headers["x-session-affinity"] = affinity_key
            kwargs["extra_headers"] = chat_headers
        elif trace_headers:
            kwargs["extra_headers"] = trace_headers

        try:
            response = await self._create_chat(kwargs, model, unmarked_messages)
        except openai.BadRequestError as exc:
            _raise_for_bad_request(exc)
            raise
        except openai.APIStatusError as exc:
            _raise_for_status_error(exc, model)
        except openai.APIConnectionError as exc:
            # Transient, but the SDK already retries connection errors at the
            # transport layer — classify honestly and fail fast rather than
            # stacking the session budget on top (ENG-673).
            raise TransientProviderError(
                "Could not reach the model provider — check your connection or try again in a moment.",
                provider="The model provider", code="connection_error", session_backoff=False,
                model=model,
            ) from exc

        choice = response.choices[0]
        message = choice.message

        content_text = message.content or ""
        reasoning_text = _extract_reasoning_text(message) if self._swe_mode else None
        if reasoning_text:
            self._observed_reasoning_content = True
        tool_calls: list[ToolCall] = []

        if message.tool_calls:
            for tc in message.tool_calls:
                # Both flags ride on the ToolCall for the session to act
                # on. See `safe_parse_tool_input`.
                parsed_input, parse_error, repaired = safe_parse_tool_input(tc.function.arguments or "")
                # The SDK types `id` as a required `str`, which an empty string
                # satisfies — a non-conforming server can still send one (ENG-2420).
                tool_calls.append(ensure_replayable_tool_call(
                    ToolCall(
                        id=tc.id,
                        name=tc.function.name,
                        input=parsed_input,
                        parse_error=parse_error,
                        repaired=repaired,
                    )
                ))

        usage_obj = response.usage
        input_tokens, cache_read_tokens, cache_creation_tokens = _split_cached_input(
            usage_obj
        )
        usage = Usage(
            input_tokens=input_tokens,
            output_tokens=usage_obj.completion_tokens if usage_obj else 0,
            # All prompt-side tokens, exactly as before this split existed
            # (the OpenAI dialect's prompt_tokens is cache-inclusive).
            context_pressure=compute_context_pressure(
                model, input_tokens + cache_read_tokens + cache_creation_tokens
            ),
            cache_read_tokens=cache_read_tokens,
            cache_creation_tokens=cache_creation_tokens,
        )
        if usage_obj is not None:
            self.log_usage(model=model, usage=usage, served_model=getattr(response, "model", None))

        raise_on_empty_response(
            content=content_text, tool_calls=tool_calls,
            stop_reason=choice.finish_reason, model=model,
        )

        return LLMResponse(
            content=content_text,
            tool_calls=tool_calls,
            usage=usage,
            stop_reason=choice.finish_reason,
            model=getattr(response, "model", None),
            reasoning_content=reasoning_text,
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
        if self._flavor == self.FLAVOR_OPENAI:
            # aclosing, not a bare `async for`: if the consumer abandons us the
            # inner generator closes now rather than at asyncgen finalization.
            inner = self._stream_via_responses(
                model=model,
                system=system,
                messages=messages,
                tools=tools,
                max_tokens=max_tokens,
                native_web_tools=native_web_tools,
                reasoning_effort=reasoning_effort,
            )
            async with aclosing(inner):
                async for event in inner:
                    yield event
            return

        oai_messages = _translate_messages(
            system,
            messages,
            supports_vision=self._supports_vision and (self._base_url or "", model) not in _IMAGE_INPUT_REFUSED,
            vision_format=self._vision_format,
            include_reasoning_content=self._supports_reasoning_content_replay(model),
        )
        unmarked_messages = oai_messages
        marks_claude_cache = self._marks_claude_cache(model)
        if marks_claude_cache or self._is_mindshub_endpoint:
            # One-off compaction calls (`router` role) never resend the same
            # transcript, so mark only the reusable system prompt (matching `complete`).
            from .tracing import get_call_role

            mark_messages = (get_call_role() or self.trace_role) != "router"
            if marks_claude_cache:
                oai_messages = _with_claude_cache_breakpoints(
                    oai_messages, model, mark_messages=mark_messages
                )
            if self._is_mindshub_endpoint:
                oai_messages = _with_minds_non_claude_cache_boundary(
                    oai_messages,
                    model,
                    pin_key=self._session_affinity_key() if mark_messages else None,
                    pin_session_context=mark_messages,
                )

        kwargs = build_chat_completion_kwargs(
            model=model,
            messages=oai_messages,
            max_tokens=max_tokens,
            stream=True,
        )
        effort = call_effort(reasoning_effort, self._reasoning_effort)
        if effort:
            kwargs["reasoning_effort"] = effort
        merged_tools: list[dict] = []
        if tools:
            merged_tools.extend(_translate_tools(tools))
        merged_tools.extend(_native_web_entries_for_flavor(self._flavor, native_web_tools))
        if merged_tools:
            kwargs["tools"] = merged_tools
        trace_headers = self._build_trace_headers()
        if self._emit_session_affinity:
            affinity_key = self._session_affinity_key()
            if (self._base_url or "", model) not in _CHAT_USER_REFUSED:
                kwargs["user"] = affinity_key
            chat_headers = dict(trace_headers or {})
            chat_headers["x-session-id"] = affinity_key
            chat_headers["x-session-affinity"] = affinity_key
            kwargs["extra_headers"] = chat_headers
        elif trace_headers:
            kwargs["extra_headers"] = trace_headers

        content_text = ""
        reasoning_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        input_tokens = 0
        output_tokens = 0
        cache_read_tokens = 0
        cache_creation_tokens = 0
        stop_reason: str | None = None
        # What the server says it is serving; every chunk carries it (ENG-1638).
        served_model: str | None = None

        # Track tool call deltas by index
        tc_state: dict[int, dict] = {}

        # True once the 200 stream has been established. Anything that fails
        # AFTER this point is mid-stream: the SDK's retry wrapper already
        # returned, so it never retried — the session must (ENG-673). A failure
        # BEFORE this (request establishment) was already SDK-retried → fail fast.
        stream_started = False
        usage_seen = False

        stream = None
        try:
            stream = await self._create_chat(kwargs, model, unmarked_messages)
            stream_started = True
            async for chunk in stream:
                served_model = getattr(chunk, "model", None) or served_model
                if chunk.usage:
                    usage_seen = True
                    (
                        input_tokens,
                        cache_read_tokens,
                        cache_creation_tokens,
                    ) = _split_cached_input(chunk.usage)
                    output_tokens = chunk.usage.completion_tokens

                if not chunk.choices:
                    continue

                delta = chunk.choices[0].delta
                finish = chunk.choices[0].finish_reason

                if finish:
                    stop_reason = finish

                # Text content
                if delta.content:
                    content_text += delta.content
                    yield StreamTextDelta(text=delta.content)

                # Reasoning content — chat.completions has no first-party
                # reasoning-summary field (that's Responses-API-only), but
                # `reasoning_content` is the de facto convention several
                # OpenAI-compatible reasoning gateways use (DeepSeek, vLLM's
                # reasoning parser, and possibly the mdb.ai passthrough for
                # non-Anthropic reasoning models). OpenRouter and Ollama name
                # the same field `reasoning`. Read both: thinking under either
                # name shows in the thinking block, and it restarts the
                # model-call deadline, which only an event resets. Read
                # defensively via getattr since the SDK's Delta model doesn't
                # declare either.
                reasoning_delta = _extract_reasoning_text(delta)
                if reasoning_delta:
                    reasoning_parts.append(reasoning_delta)
                    yield StreamReasoningDelta(text=reasoning_delta)

                # Tool call deltas
                if delta.tool_calls:
                    for tc_delta in delta.tool_calls:
                        idx = tc_delta.index
                        if idx not in tc_state:
                            # New tool call
                            tc_state[idx] = {
                                "id": tc_delta.id or "",
                                "name": tc_delta.function.name
                                if tc_delta.function and tc_delta.function.name
                                else "",
                                "args_parts": [],
                                # Whether a Start was actually emitted for this
                                # call. Recorded rather than re-derived at the
                                # End: id and name can BOTH be filled in by a
                                # later chunk (the branch just below), so
                                # re-testing them there would answer "are they
                                # set now", not "did we announce this call" —
                                # and emit an End for a step the consumer never
                                # opened (ENG-2420).
                                "started": False,
                            }
                            if tc_state[idx]["id"] and tc_state[idx]["name"]:
                                tc_state[idx]["started"] = True
                                yield StreamToolUseStart(
                                    id=tc_state[idx]["id"],
                                    name=tc_state[idx]["name"],
                                )
                        else:
                            # Update id/name if provided in later chunks
                            if tc_delta.id:
                                tc_state[idx]["id"] = tc_delta.id
                            if tc_delta.function and tc_delta.function.name:
                                tc_state[idx]["name"] = tc_delta.function.name

                        # Accumulate argument fragments
                        if tc_delta.function and tc_delta.function.arguments:
                            tc_state[idx]["args_parts"].append(
                                tc_delta.function.arguments
                            )
                            yield StreamToolUseDelta(
                                id=tc_state[idx]["id"],
                                json_delta=tc_delta.function.arguments,
                            )
        except openai.BadRequestError as exc:
            _raise_for_bad_request(exc)
            raise
        except openai.APIStatusError as exc:
            _raise_for_status_error(exc, model)
        except (openai.APIConnectionError, STREAM_DROP_ERROR) as exc:
            # A connection error here is retryable. If it dropped mid-stream
            # (after the 200), the SDK never retried it → the session must back
            # off and retry. If it failed during request establishment, the SDK
            # already retried → fail fast (no second budget on top). (ENG-673)
            raise TransientProviderError(
                "Lost the connection to the model provider mid-response — try again in a moment."
                if stream_started
                else "Could not reach the model provider — check your connection or try again in a moment.",
                provider="The model provider", code="connection_error",
                session_backoff=stream_started, model=model,
            ) from exc
        except openai.APIError as exc:
            # A mid-stream SSE `error` event (server_error / overloaded) arrives
            # as a BARE APIError with no status_code — NOT an APIStatusError — so
            # it slips past the handlers above. The SDK already consumed the 200,
            # so it never retried it → the session must back off and retry, and we
            # must classify it here or it surfaces as an opaque generic error on
            # the OpenAI/MindsHub path (ENG-673, Sam's review). Body type sits at
            # the top level (SDK-unwrapped); classify_transient handles that shape.
            # A gate billing denial smuggled into an open stream (defensive — the
            # M3 gate denies pre-stream today): permanent, so it must fail fast
            # onto its billing card, not enter the 30s stream_error backoff
            # and surface as a misleading "provider overloaded" (ENG-1169).
            # Checked BEFORE the transient classifier — permanent-first, the
            # same policy as the request-time mapper — so a wallet denial that
            # also carries a transient-looking `type` still fails fast.
            # `mindshub_billing_stop` origin-checks it like the request-time
            # mapper. NOT a no-op: an earlier revision claimed a mid-stream
            # error carries no recoverable host so this was almost always inert,
            # and that was wrong in the most dangerous direction. The bare
            # `openai.APIError` raised here has no `.response` but DOES carry
            # `.request` with the real URL, and answering 200 with the wallet
            # code smuggled into an SSE frame is the remote's choice — so this
            # is precisely where a hostile BYOK endpoint would aim.
            # `response_origin_host` now falls back to `.request`, which is what
            # makes this gate real.
            billing_stop = mindshub_billing_stop(
                exc=exc, body=getattr(exc, "body", None), status_code=None,
            )
            if billing_stop is not None:
                raise billing_stop from exc
            transient = classify_transient(
                getattr(exc, "status_code", None), getattr(exc, "body", None),
                provider="The model provider", model=model,
            )
            if transient is not None:
                log_transient_provider_error(logger=logger, error=transient)
                raise transient from exc
            raise TransientProviderError(
                "The model provider failed mid-response — try again in a moment.",
                provider="The model provider", code="stream_error",
                session_backoff=True, model=model,
            ) from exc

        finally:
            await _aclose_stream(stream)

        usage = Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            context_pressure=compute_context_pressure(
                model, input_tokens + cache_read_tokens + cache_creation_tokens
            ),
            cache_read_tokens=cache_read_tokens,
            cache_creation_tokens=cache_creation_tokens,
        )
        if usage_seen:
            self.log_usage(model=model, usage=usage, served_model=served_model)

        # Finalize tool calls. Same safe-parse protection as the
        # non-streaming path — a model cut off mid-JSON-arguments
        # would otherwise crash the whole turn here with an opaque
        # JSONDecodeError. parse_error rides along on the ToolCall so
        # the session dispatcher can short-circuit with a structured
        # recovery tool_result.
        for idx in sorted(tc_state):
            info = tc_state[idx]
            raw_json = "".join(info["args_parts"])
            parsed, parse_error, repaired = safe_parse_tool_input(raw_json)
            # `info["id"]` is seeded `tc_delta.id or ""` and only updated when a
            # later chunk carries one, so a provider that never sends an id
            # leaves it empty here (ENG-2420).
            tool_calls.append(ensure_replayable_tool_call(ToolCall(
                id=info["id"], name=info["name"], input=parsed,
                parse_error=parse_error, repaired=repaired,
            )))
            # Gated on whether a Start was actually emitted, and carrying the
            # ORIGINAL id rather than a minted one: a call that never announced
            # a Start must not emit an End, or the consumer is left with a step
            # it cannot retire (review: pnewsam on #471, reported against the
            # Anthropic reader — this is the same shape).
            if info["started"]:
                yield StreamToolUseEnd(id=info["id"])

        # Missing finish_reason is ambiguous: it's a genuine truncation only when
        # the stream produced NOTHING (empty + no terminal marker). A stream that
        # produced content/tool_calls but no finish_reason is almost always a
        # provider that just doesn't report one (many OpenAI-compatible endpoints)
        # — treating THAT as truncated would discard a complete, good answer, so
        # we log and pass it through. Only the truly-empty case is transient
        # (fail-fast: a persistently-malformed endpoint must not loop). (ENG-673)
        if stop_reason is None:
            if content_text or tool_calls:
                logger.warning("stream ended with no finish_reason but produced output — "
                               "passing through (provider likely omits finish_reason)")
            else:
                logger.warning("stream ended empty with no finish_reason — treating as truncated")
                # Deliberate carve-out (ENG-673): fires ONLY on a stream that
                # produced NOTHING. An empty-from-start 200 is a weak incident
                # signal and a strong broken/misconfigured-endpoint signal, so it
                # fails fast rather than looping the 30s budget on an endpoint that
                # never emits. Genuine mid-incident silence surfaces instead as a
                # connection drop / read timeout / SSE error — all of which DO back
                # off above. Keeps a persistently-malformed endpoint from looping.
                raise TransientProviderError(
                    "The model provider ended the response early — try again in a moment.",
                    provider="The model provider", code="truncated_stream",
                    session_backoff=False, model=model,
                )

        reasoning_text = ("".join(reasoning_parts) or None) if self._swe_mode else None
        if reasoning_text:
            self._observed_reasoning_content = True

        yield StreamComplete(
            response=LLMResponse(
                content=content_text,
                tool_calls=tool_calls,
                usage=usage,
                stop_reason=stop_reason,
                model=served_model,
                reasoning_content=reasoning_text,
            )
        )

    # ─────────────────────────────────────────────────────────────────────
    # Responses API path — used for ``flavor="openai"`` (BYOK direct OpenAI)
    # ─────────────────────────────────────────────────────────────────────

    def _build_responses_kwargs(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict],
        tools: list[dict] | None,
        tool_choice: dict | None,
        max_tokens: int,
        native_web_tools: set[str] | None,
        reasoning_effort: str | None = None,
    ) -> dict:
        """Common Responses API kwargs for both ``complete`` and ``stream``."""
        responses_input = _translate_messages_to_responses_input(
            messages, supports_vision=self._supports_vision
        )
        kwargs: dict = {
            "model": model,
            "input": responses_input,
            "max_output_tokens": max_tokens,
        }
        from .prompt_builder import SESSION_CONTEXT_MARKER

        minds_split = (
            _split_minds_non_claude_system(system)
            if (
                self._flavor == self.FLAVOR_OPENAI
                and self._is_mindshub_endpoint
                and not any(word in model.lower() for word in _CLAUDE_MODEL_WORDS)
            )
            else None
        )
        if minds_split is not None:
            # MindsHub /v1/responses merges developer messages and ignores
            # explicit prompt_cache_breakpoint on non-Claude models, placing its
            # automatic prefix cache boundary after `instructions` + `tools`.
            # Keep universal + project-static sections in `instructions` and
            # move only the volatile per-conversation tail into a pinned leading
            # `user` item for cross-conversation and multi-turn cache hits.
            static, marker, session = minds_split
            from .tracing import get_call_role

            pin_session = (get_call_role() or self.trace_role) != "router"
            kwargs["instructions"] = static
            kwargs["input"] = _with_minds_non_claude_responses_session(
                responses_input,
                static=static,
                session=session,
                marker=marker,
                pin_key=self._session_affinity_key() if pin_session else None,
                pin_session_context=pin_session,
            )
        elif (
            self._flavor == self.FLAVOR_OPENAI
            and system.count(SESSION_CONTEXT_MARKER) == 1
            and (self._base_url or "", model) not in _CACHE_BREAKPOINT_REFUSED
        ):
            # The shared part ends in an explicit cache breakpoint, so it is read
            # from cache by every session, not only by later turns of this one.
            static, session = system.split(SESSION_CONTEXT_MARKER, 1)
            kwargs["input"] = _shared_prompt_input(static, SESSION_CONTEXT_MARKER + session) + responses_input
        elif system:
            kwargs["instructions"] = system
        effort = call_effort(reasoning_effort, self._reasoning_effort)
        if effort:
            # "summary": "auto" asks the Responses API to also stream a
            # natural-language summary of the reasoning itself (as
            # response.reasoning_summary_text.delta events) — without it,
            # reasoning happens server-side but is never surfaced to us at
            # all. Safe to always pair with effort: only sent when effort
            # is already set, which is itself gated to reasoning-capable
            # models by the caller (see AntonSettings.planning_reasoning_effort).
            kwargs["reasoning"] = {"effort": effort}
            if self._reasoning_summary:
                kwargs["reasoning"]["summary"] = "auto"

        merged_tools: list[dict] = []
        if tools:
            merged_tools.extend(_translate_tools_to_responses(tools))
        merged_tools.extend(_native_web_entries_for_flavor(self._flavor, native_web_tools))
        if merged_tools:
            kwargs["tools"] = merged_tools
        if tool_choice:
            kwargs["tool_choice"] = _translate_tool_choice_to_responses(tool_choice)
        if (
            self._flavor == self.FLAVOR_OPENAI
            and (self._base_url or "", model) not in _PROMPT_CACHE_KEY_REFUSED
        ):
            kwargs["prompt_cache_key"] = self._session_affinity_key()
        # Same trace headers as the chat.completions path.
        trace_headers = self._build_trace_headers()
        if trace_headers:
            kwargs["extra_headers"] = trace_headers
        # `store` is left at the provider default on purpose. store=False was
        # measured to slow every later prompt-cache hit on the prefix it
        # wrote (gpt-6.1-sol, 2026-10-02: time to first text 2.5-2.8 s vs
        # 1.75-1.9 s on identical prefixes), and this path depends on cross-
        # call cache hits. Retention then follows the key owner's OpenAI
        # organisation settings.
        return kwargs

    async def _create_response(self, kwargs: dict):
        """``responses.create``, retried once without the reasoning summary when
        the account may not request one.

        chat.completions never asks for a summary, so on that transport such an
        account works; here the same account would get a 400 on every call. The
        refusal happens before any output, so the retry is a clean re-issue.
        """
        try:
            return await self._client.responses.create(**kwargs)
        except openai.UnprocessableEntityError as exc:
            # A strict proxy may refuse the new field with a 422 (FastAPI ``detail``).
            if "prompt_cache_key" in kwargs and _rejects_prompt_cache_key(exc):
                logger.warning("prompt_cache_key refused for %s; continuing without it",
                               kwargs.get("model"))
                _PROMPT_CACHE_KEY_REFUSED.add((self._base_url or "", kwargs.get("model") or ""))
                return await self._create_response({k: v for k, v in kwargs.items() if k != "prompt_cache_key"})
            raise
        except openai.BadRequestError as exc:
            if _has_cache_breakpoint(kwargs) and _rejects_cache_breakpoint(exc):
                logger.warning("explicit prompt cache breakpoints refused for %s; continuing without them",
                               kwargs.get("model"))
                _CACHE_BREAKPOINT_REFUSED.add((self._base_url or "", kwargs.get("model") or ""))
                return await self._create_response(_without_cache_breakpoint(kwargs))
            if "prompt_cache_key" in kwargs and _rejects_prompt_cache_key(exc):
                logger.warning("prompt_cache_key refused for %s; continuing without it",
                               kwargs.get("model"))
                _PROMPT_CACHE_KEY_REFUSED.add((self._base_url or "", kwargs.get("model") or ""))
                return await self._create_response({k: v for k, v in kwargs.items() if k != "prompt_cache_key"})
            reasoning = kwargs.get("reasoning") or {}
            if "summary" not in reasoning or not _rejects_reasoning_summary(exc):
                raise
            logger.warning("reasoning summaries refused for this account; continuing without them")
            self._reasoning_summary = False
            retry = dict(kwargs, reasoning={k: v for k, v in reasoning.items() if k != "summary"})
            return await self._client.responses.create(**retry)

    async def _complete_via_responses(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict],
        tools: list[dict] | None,
        tool_choice: dict | None,
        max_tokens: int,
        native_web_tools: set[str] | None,
        reasoning_effort: str | None = None,
    ) -> LLMResponse:
        kwargs = self._build_responses_kwargs(
            model=model,
            system=system,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            max_tokens=max_tokens,
            native_web_tools=native_web_tools,
            reasoning_effort=reasoning_effort,
        )

        try:
            response = await self._create_response(kwargs)
        except openai.BadRequestError as exc:
            _raise_for_bad_request(exc)
            raise
        except openai.APIStatusError as exc:
            _raise_for_status_error(exc, model)
        except openai.APIConnectionError as exc:
            # Transient, but the SDK already retries connection errors at the
            # transport layer — classify honestly and fail fast rather than
            # stacking the session budget on top (ENG-673).
            raise TransientProviderError(
                "Could not reach the model provider — check your connection or try again in a moment.",
                provider="The model provider", code="connection_error", session_backoff=False,
                model=model,
            ) from exc

        if getattr(response, "usage", None) is not None:
            self.log_usage(
                model=model, usage=_responses_usage(response, model),
                served_model=getattr(response, "model", None),
            )
        return _parse_response_object(response, model)

    async def _stream_via_responses(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict],
        tools: list[dict] | None,
        max_tokens: int,
        native_web_tools: set[str] | None,
        reasoning_effort: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        kwargs = self._build_responses_kwargs(
            model=model,
            system=system,
            messages=messages,
            tools=tools,
            tool_choice=None,  # streaming path does not force tool_choice today
            max_tokens=max_tokens,
            native_web_tools=native_web_tools,
            reasoning_effort=reasoning_effort,
        )
        kwargs["stream"] = True

        content_text = ""
        tool_calls: list[ToolCall] = []
        input_tokens = 0
        output_tokens = 0
        cache_read_tokens = 0
        cache_creation_tokens = 0
        stop_reason: str | None = None
        served_model: str | None = None  # from the final Response object (ENG-1638)
        usage_seen = False

        # Map output_index → in-flight function-call state. Responses API uses
        # a per-output_index stable handle for streaming arguments.
        fc_state: dict[int, dict] = {}

        # See the chat-completions path: True once the 200 stream is established;
        # a failure after this is mid-stream and was never SDK-retried (ENG-673).
        stream_started = False

        stream = None
        try:
            stream = await self._create_response(kwargs)
            stream_started = True
            async for event in stream:
                etype = getattr(event, "type", "")

                # Text deltas
                if etype == "response.output_text.delta":
                    delta = getattr(event, "delta", "")
                    if delta:
                        content_text += delta
                        yield StreamTextDelta(text=delta)

                # The model's own reasoning summary — not the final answer.
                # Only arrives when `reasoning.summary` was requested (see
                # _build_responses_kwargs, gated on the call's effort).
                elif etype == "response.reasoning_summary_text.delta":
                    delta = getattr(event, "delta", "")
                    if delta:
                        yield StreamReasoningDelta(text=delta)

                # New output item (could be a function_call, server-tool call,
                # or message). We only need to react when a function_call
                # appears so we can emit the StreamToolUseStart with id+name.
                elif etype == "response.output_item.added":
                    item = getattr(event, "item", None)
                    item_type = getattr(item, "type", None)
                    if item_type == "function_call":
                        idx = event.output_index
                        call_id = getattr(item, "call_id", "") or getattr(item, "id", "")
                        name = getattr(item, "name", "") or ""
                        # `started` for the same reason as the chat-completions
                        # reader: an `output_item.added` carrying a good
                        # `call_id` but a blank name emits no Start, and gating
                        # the End on the id alone then closed a step that was
                        # never opened (ENG-2420).
                        fc_state[idx] = {
                            "call_id": call_id, "name": name,
                            "args_parts": [], "started": False,
                        }
                        if call_id and name:
                            fc_state[idx]["started"] = True
                            yield StreamToolUseStart(id=call_id, name=name)

                # Function-call argument deltas
                elif etype == "response.function_call_arguments.delta":
                    idx = event.output_index
                    delta = getattr(event, "delta", "")
                    info = fc_state.get(idx)
                    if info is None:
                        # output_item.added didn't surface this call yet — buffer
                        info = {
                            "call_id": "", "name": "", "args_parts": [],
                            "started": False,
                        }
                        fc_state[idx] = info
                    info["args_parts"].append(delta)
                    if info["call_id"]:
                        yield StreamToolUseDelta(id=info["call_id"], json_delta=delta)

                # Function-call arguments complete — finalize this call.
                elif etype == "response.function_call_arguments.done":
                    idx = event.output_index
                    info = fc_state.pop(idx, None)
                    if info is None:
                        continue
                    raw_json = "".join(info["args_parts"]) or getattr(
                        event, "arguments", ""
                    )
                    # Parsed through the shared helper rather than `json.loads`:
                    # a body cut mid-JSON must not raise out of this generator,
                    # and the flags are what let the session refuse the call.
                    parsed, parse_error, repaired = safe_parse_tool_input(raw_json)
                    # The three yields around this append were already guarded
                    # on a truthy id; this append was not, which is how an
                    # id-less call reached history and 400'd every later
                    # request in the conversation (ENG-2420).
                    tool_calls.append(ensure_replayable_tool_call(
                        ToolCall(
                            id=info["call_id"], name=info["name"], input=parsed,
                            parse_error=parse_error, repaired=repaired,
                        )
                    ))
                    if info["started"]:
                        yield StreamToolUseEnd(id=info["call_id"])

                # Terminal event carries the resolved Response object with
                # usage/stop_reason. `incomplete` is the token-budget cut: it
                # must report usage and "length" like `completed` reports
                # its stop, or truncation recovery never sees it.
                elif etype in ("response.completed", "response.incomplete"):
                    final_response = getattr(event, "response", None)
                    if final_response is not None:
                        usage = getattr(final_response, "usage", None)
                        if usage is not None:
                            usage_seen = True
                            (
                                input_tokens,
                                cache_read_tokens,
                                cache_creation_tokens,
                            ) = _split_cached_input(usage)
                            output_tokens = getattr(usage, "output_tokens", 0) or 0
                        stop_reason = _responses_stop_reason(final_response)
                        served_model = getattr(final_response, "model", None) or served_model

                # A failed response and a stream `error` event both arrive as
                # ordinary events (the SDK only raises on a top-level `error`
                # key). Unhandled, the stream just ended and the failure looked
                # like an empty answer. Raised as the bare APIError the SDK
                # raises for a mid-stream SSE error, so the handler below
                # classifies it the same way (billing stop, a code that names
                # its cause, transient, or stream_error with backoff).
                elif etype in ("response.failed", "error"):
                    failed = getattr(event, "response", None) if etype == "response.failed" else None
                    if getattr(failed, "usage", None) is not None:
                        # Billed though it failed, and this raise skips the usage line below.
                        self.log_usage(model=model, usage=_responses_usage(failed, model),
                                       served_model=getattr(failed, "model", None))
                    error = (getattr(getattr(event, "response", None), "error", None)
                             if etype == "response.failed" else event)
                    body = _responses_error_body(error)
                    raise openai.APIError(body["message"], _stream_request(stream), body=body)
        except openai.BadRequestError as exc:
            _raise_for_bad_request(exc)
            raise
        except openai.APIStatusError as exc:
            _raise_for_status_error(exc, model)
        except (openai.APIConnectionError, STREAM_DROP_ERROR) as exc:
            # A connection error here is retryable. Mid-stream (after the 200) was
            # never SDK-retried → session backs off; request-establishment was
            # already SDK-retried → fail fast (ENG-673).
            raise TransientProviderError(
                "Lost the connection to the model provider mid-response — try again in a moment."
                if stream_started
                else "Could not reach the model provider — check your connection or try again in a moment.",
                provider="The model provider", code="connection_error",
                session_backoff=stream_started, model=model,
            ) from exc
        except openai.APIError as exc:
            # Bare mid-stream SSE error (no status_code) — not an APIStatusError,
            # so it slips past the handlers above; the SDK already consumed the
            # 200 and never retried it → the session must back off (ENG-673).
            # A gate billing denial smuggled into an open stream (defensive — the
            # M3 gate denies pre-stream today): permanent, so it must fail fast
            # onto its billing card, not enter the 30s stream_error backoff
            # and surface as a misleading "provider overloaded" (ENG-1169).
            # Checked BEFORE the transient classifier — permanent-first, the
            # same policy as the request-time mapper — so a wallet denial that
            # also carries a transient-looking `type` still fails fast.
            # `mindshub_billing_stop` origin-checks it like the request-time
            # mapper. NOT a no-op: an earlier revision claimed a mid-stream
            # error carries no recoverable host so this was almost always inert,
            # and that was wrong in the most dangerous direction. The bare
            # `openai.APIError` raised here has no `.response` but DOES carry
            # `.request` with the real URL, and answering 200 with the wallet
            # code smuggled into an SSE frame is the remote's choice — so this
            # is precisely where a hostile BYOK endpoint would aim.
            # `response_origin_host` now falls back to `.request`, which is what
            # makes this gate real.
            billing_stop = mindshub_billing_stop(
                exc=exc, body=getattr(exc, "body", None), status_code=None,
            )
            if billing_stop is not None:
                raise billing_stop from exc
            # A code that names its cause gets that cause's handling instead of
            # the incident backoff: compaction, the rate-limit wait for a rate
            # limit, the image repair, or a visible refusal. Covers both the
            # event raised above and an `error` event the SDK raised itself.
            named = classify_responses_failure(
                getattr(exc, "body", None), provider="The model provider", model=model,
            )
            if named is not None:
                raise named from exc
            transient = classify_transient(
                getattr(exc, "status_code", None), getattr(exc, "body", None),
                provider="The model provider", model=model,
            )
            if transient is not None:
                log_transient_provider_error(logger=logger, error=transient)
                raise transient from exc
            raise TransientProviderError(
                "The model provider failed mid-response — try again in a moment.",
                provider="The model provider", code="stream_error",
                session_backoff=True, model=model,
            ) from exc

        finally:
            await _aclose_stream(stream)

        # Calls still open here never saw `.done` (the stream was cut at the
        # token budget): finalize them like the chat reader so a cut call
        # reaches the session flagged instead of vanishing.
        for idx in sorted(fc_state):
            info = fc_state[idx]
            parsed, parse_error, repaired = safe_parse_tool_input(
                "".join(info["args_parts"])
            )
            tool_calls.append(ensure_replayable_tool_call(ToolCall(
                id=info["call_id"], name=info["name"], input=parsed,
                parse_error=parse_error, repaired=repaired,
            )))
            if info["started"]:
                yield StreamToolUseEnd(id=info["call_id"])

        usage = Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            context_pressure=compute_context_pressure(
                model, input_tokens + cache_read_tokens + cache_creation_tokens
            ),
            cache_read_tokens=cache_read_tokens,
            cache_creation_tokens=cache_creation_tokens,
        )
        if usage_seen:
            self.log_usage(model=model, usage=usage, served_model=served_model)

        # Same rule as the chat.completions reader (ENG-673): a stream that
        # ended with no terminal event and produced nothing was cut, and must
        # fail fast rather than hand back an empty answer.
        if stop_reason is None:
            if content_text or tool_calls:
                logger.warning("responses stream ended with no terminal event but produced "
                               "output — passing through")
            else:
                logger.warning("responses stream ended empty with no terminal event — "
                               "treating as truncated")
                raise TransientProviderError(
                    "The model provider ended the response early — try again in a moment.",
                    provider="The model provider", code="truncated_stream",
                    session_backoff=False, model=model,
                )

        yield StreamComplete(
            response=LLMResponse(
                content=content_text,
                tool_calls=tool_calls,
                usage=usage,
                stop_reason=stop_reason,
                model=served_model,
            )
        )


def _stream_request(stream):
    """The httpx request behind an SDK stream, or None (fakes, odd transports)."""
    try:
        return stream.response.request
    except Exception:
        return None


def _responses_stop_reason(response) -> str | None:
    """The Responses API ``status`` as the stop reason the session reads.

    A response cut at ``max_output_tokens`` comes back ``incomplete``; it is
    reported as ``"length"`` (the chat.completions word) so ``looks_truncated``
    and the session's truncation recovery fire on this transport too. Other
    incomplete reasons (``content_filter``, ...) pass through by name.
    """
    status = getattr(response, "status", None)
    if status != "incomplete":
        return status
    reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
    return "length" if reason in (None, "max_output_tokens") else reason


def _responses_error_body(error) -> dict:
    """``{"code", "message"}`` from a Responses ``error`` (object, dict or None).

    No ``type`` key: the classifier reads ``type`` before ``code``, and the
    Responses error event's ``type`` is the literal ``"error"``.
    """
    if isinstance(error, dict):
        code, message = error.get("code"), error.get("message")
    else:
        code, message = getattr(error, "code", None), getattr(error, "message", None)
    return {"code": code, "message": message or "The model provider failed the response."}


def _parse_response_object(response, model: str) -> LLMResponse:
    """Convert a Responses API ``Response`` object into our unified ``LLMResponse``.

    The response contains an ``output`` array of items: messages (with
    ``output_text`` content blocks), function calls (with ``call_id``,
    ``name``, ``arguments``), and server-tool calls (web_search etc.) which we
    intentionally drop because their effects are already incorporated into the
    model's text content.
    """
    content_text = ""
    tool_calls: list[ToolCall] = []

    for item in response.output or []:
        item_type = getattr(item, "type", "")
        if item_type == "message":
            for content_block in getattr(item, "content", []) or []:
                if getattr(content_block, "type", "") == "output_text":
                    content_text += getattr(content_block, "text", "") or ""
        elif item_type == "function_call":
            call_id = getattr(item, "call_id", "") or getattr(item, "id", "")
            name = getattr(item, "name", "") or ""
            args_str = getattr(item, "arguments", "") or ""
            # Shared parse, not a bare `json.loads` with the error swallowed
            # into `{}`: an empty dict cannot be told apart from a call the
            # model deliberately sent with no arguments.
            parsed, parse_error, repaired = safe_parse_tool_input(args_str)
            # Same `or ""` fallback as the streaming reader, same consequence.
            tool_calls.append(ensure_replayable_tool_call(ToolCall(
                id=call_id, name=name, input=parsed,
                parse_error=parse_error, repaired=repaired,
            )))
        # Other item types (web_search_call, reasoning, etc.) are skipped —
        # the model's output_text already incorporates their effects.

    if getattr(response, "status", None) == "failed":
        body = _responses_error_body(getattr(response, "error", None))
        named = classify_responses_failure(body, provider="The model provider", model=model)
        if named is not None:
            raise named
        raise classify_transient(
            None, body, provider="The model provider", model=model,
        ) or TransientProviderError(
            "The model provider failed the response — try again in a moment.",
            provider="The model provider", code=body["code"] or "response_failed",
            session_backoff=False, model=model,
        )
    status = _responses_stop_reason(response)
    raise_on_empty_response(
        content=content_text, tool_calls=tool_calls, stop_reason=status, model=model,
    )

    return LLMResponse(
        content=content_text,
        tool_calls=tool_calls,
        usage=_responses_usage(response, model),
        stop_reason=status,
        model=getattr(response, "model", None),
    )


def _responses_usage(response, model: str) -> Usage:
    usage = getattr(response, "usage", None)
    # `or 0` guards an explicit None (the attr is present but null) — the
    # Responses API returns usage.input_tokens=None on web-search responses,
    # which a bare getattr default does NOT catch. Mirrors the streaming path.
    input_tokens, cache_read_tokens, cache_creation_tokens = _split_cached_input(usage)
    output_tokens = (getattr(usage, "output_tokens", 0) or 0) if usage else 0
    return Usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        context_pressure=compute_context_pressure(
            model, input_tokens + cache_read_tokens + cache_creation_tokens
        ),
        cache_read_tokens=cache_read_tokens,
        cache_creation_tokens=cache_creation_tokens,
    )
