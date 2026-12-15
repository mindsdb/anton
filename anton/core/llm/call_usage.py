"""A content-free record of one provider call, for a host observing a turn."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Annotated, Literal, TypeGuard
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

# Mirrored by cowork-server's factory.engine_inference.NO_FAILOVER_MODELS.
NO_FAILOVER_MODELS = frozenset({"glm-flash-5-3", "gpt-sol-6-1"})

MAX_COUNT = 2**63 - 1
Count = Annotated[int, Field(strict=True, ge=0, le=MAX_COUNT)]
Identifier = Annotated[str, Field(strict=True, min_length=1)]


def local_request_id() -> str:
    """Identify an attempt even if the upstream omitted its reply ID."""
    return f"anton-{uuid4()}"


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
        counts = [values.get(k, 0) for k in lanes]
        if all(type(n) is int and 0 <= n <= MAX_COUNT for n in counts):
            inputs = ("input_tokens", "cache_read_tokens", "cache_creation_tokens", "image_input_tokens")
            if sum(values.get(k, 0) for k in inputs) <= MAX_COUNT:
                return values
        return {**values, **dict.fromkeys(lanes, 0), "status": "error"}


@dataclass(frozen=True)
class UsageObserver:
    sink: Callable[[ProviderUsageRecord], None]
    disable_model_failover: bool
    on_gateway_request: Callable[[str], None] | None


_observer: ContextVar[UsageObserver | None] = ContextVar("anton_usage_observer", default=None)
_artifact: ContextVar[bool] = ContextVar("anton_artifact_usage", default=False)


@contextmanager
def observe_usage(
    sink: Callable[[ProviderUsageRecord], None], *, disable_model_failover: bool = True,
    on_gateway_request: Callable[[str], None] | None = None,
) -> Iterator[None]:
    """Observe calls in this context and the asynchronous work it starts."""
    token = _observer.set(UsageObserver(sink, disable_model_failover, on_gateway_request))
    try:
        yield
    finally:
        _observer.reset(token)


def current_usage_observer() -> UsageObserver | None:
    return _observer.get()


def emit_usage(record: ProviderUsageRecord) -> None:
    observer = current_usage_observer()
    if observer is not None:
        observer.sink(record)


@contextmanager
def artifact_usage() -> Iterator[None]:
    """Mark planning and coding calls of the artifact generator, including its child tasks."""
    token = _artifact.set(True)
    try:
        yield
    finally:
        _artifact.reset(token)


def usage_role(role: str | None) -> str | None:
    if _artifact.get() and role in ("planning", "coding"):
        return f"artifact_{role}"
    return role
