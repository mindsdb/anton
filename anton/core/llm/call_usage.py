"""A content-free record of one provider call, for a host observing a turn."""

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Annotated, Literal, TypeGuard
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

logger = logging.getLogger(__name__)

# Mirrored by cowork-server's factory.engine_inference.NO_FAILOVER_MODELS.
NO_FAILOVER_MODELS = frozenset({"glm-flash-5-3", "gpt-sol-6-1"})

MAX_COUNT = 2**63 - 1
Count = Annotated[int, Field(strict=True, ge=0, le=MAX_COUNT)]
Identifier = Annotated[str, Field(strict=True, min_length=1)]


def local_request_id() -> str:
    """Identify an attempt even if the upstream omitted its reply ID."""
    return f"anton-{uuid4()}"


def new_attempt_id() -> str:
    """A per-dispatch identity that a tagged gateway can accept as a trace ID."""
    return uuid4().hex


@dataclass(frozen=True)
class CallStart:
    """Identity and clocks for one provider dispatch, before its reply ID exists."""
    attempt_id: str = field(default_factory=new_attempt_id)
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    monotonic: float = field(default_factory=time.monotonic)

    def elapsed_ms(self) -> int:
        return round(max(0.0, time.monotonic() - self.monotonic) * 1000)


def valid_count(value: object) -> TypeGuard[int]:
    return type(value) is int and 0 <= value <= MAX_COUNT


def _usable_id(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip()) and value.isprintable()


def provider_reply_id(value: object) -> str:
    """Keep the SDK's ID regardless of length; mint one only for an unusable ID."""
    return value if _usable_id(value) else local_request_id()


class ProviderUsageRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: Identifier
    served_model: Identifier | None = None
    provider: Identifier
    role: str | None = None
    agent_id: Identifier | None = None
    attempt_id: Identifier = Field(default_factory=new_attempt_id)
    request_id: Identifier = Field(default_factory=local_request_id)
    timestamp: AwareDatetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    latency_ms: Count = 0
    status: Literal["ok", "error"] = "ok"
    # On an error with no final usage, these fields are unknown. Consumers
    # must use status when deciding whether a request can be priced.
    input_tokens: Count = 0
    output_tokens: Count = 0
    cache_read_tokens: Count = 0
    cache_creation_tokens: Count = 0
    reasoning_tokens: Count = 0
    image_input_tokens: Count = 0
    image_output_tokens: Count = 0
    web_search_requests: Count = 0
    gateway_session_id: str | None = None

    @field_validator("model", "provider", "served_model", mode="before")
    @classmethod
    def _valid_name(cls, value: object, info: ValidationInfo) -> str | None:
        if value is None and info.field_name == "served_model":
            return None
        # A bad model is unpriced. Substituting the requested alias here
        # would bill the wrong catalog row.
        return value if _usable_id(value) else "unknown"

    @field_validator("request_id", mode="before")
    @classmethod
    def _valid_reply_id(cls, value: object) -> str:
        return provider_reply_id(value)

    @model_validator(mode="before")
    @classmethod
    def _representable_counts(cls, values):
        """A provider's malformed usage cannot become a priced zero or abort its reply."""
        if not isinstance(values, dict):
            return values
        lanes = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens",
                 "reasoning_tokens", "image_input_tokens", "image_output_tokens", "web_search_requests")
        invalid = {key: 0 for key in lanes if not valid_count(values.get(key, 0))}
        counts = {**values, **invalid}
        inputs = ("input_tokens", "cache_read_tokens", "cache_creation_tokens", "image_input_tokens")
        if sum(counts.get(key, 0) for key in inputs) > MAX_COUNT:
            invalid.update(dict.fromkeys(inputs, 0))
        return {**values, **invalid, "status": "error"} if invalid else values


@dataclass(frozen=True)
class UsageObserver:
    sink: Callable[[ProviderUsageRecord], None]
    disable_model_failover: bool
    on_gateway_request: Callable[[str], None] | None
    on_gateway_attempt: Callable[[str, str | None], None] | None = None

    def record(self, receipt: ProviderUsageRecord) -> None:
        try:
            self.sink(receipt)
        except Exception as exc:
            # Never retry a paid call because its host failed to store a receipt.
            logger.error("Host usage receipt callback failed for %s (%s)", receipt.attempt_id, type(exc).__name__)

    def gateway_request(self, session_id: str) -> None:
        if self.on_gateway_request is None:
            return
        try:
            self.on_gateway_request(session_id)
        except Exception as exc:
            logger.error("Host gateway request callback failed (%s)", type(exc).__name__)

    def gateway_attempt(self, session_id: str, trace_id: str | None) -> None:
        if self.on_gateway_attempt is None:
            return
        try:
            self.on_gateway_attempt(session_id, trace_id)
        except Exception as exc:
            logger.error("Host gateway attempt callback failed (%s)", type(exc).__name__)


_observer: ContextVar[UsageObserver | None] = ContextVar("anton_usage_observer", default=None)
_artifact: ContextVar[str | None] = ContextVar("anton_artifact_usage", default=None)


@contextmanager
def observe_usage(
    sink: Callable[[ProviderUsageRecord], None], *, disable_model_failover: bool = False,
    on_gateway_request: Callable[[str], None] | None = None,
    on_gateway_attempt: Callable[[str, str | None], None] | None = None,
) -> Iterator[None]:
    """Observe calls in this context and the asynchronous work it starts.

    on_gateway_attempt opts tagged MindsHub requests into a per-attempt trace.
    Its second argument is the attempt ID, or None when an existing trace wins.
    All callbacks report telemetry. Callback failures are logged, and the request
    or its provider reply continues. Hosts needing guaranteed delivery must retain
    their own durable queue. Set disable_model_failover explicitly to change routing.
    """
    token = _observer.set(UsageObserver(sink, disable_model_failover, on_gateway_request, on_gateway_attempt))
    try:
        yield
    finally:
        _observer.reset(token)


def current_usage_observer() -> UsageObserver | None:
    return _observer.get()


def emit_usage(record: ProviderUsageRecord) -> None:
    observer = current_usage_observer()
    if observer is not None:
        observer.record(record)


@contextmanager
def artifact_usage() -> Iterator[None]:
    """Mark planning and coding calls of the artifact generator, including its child tasks."""
    token = _artifact.set(local_request_id())
    try:
        yield
    finally:
        _artifact.reset(token)


def artifact_agent_id(role: str | None) -> str | None:
    return _artifact.get() if role in ("planning", "coding") else None


def usage_role(role: str | None) -> str | None:
    if artifact_agent_id(role) is not None:
        return f"artifact_{role}"
    return role
