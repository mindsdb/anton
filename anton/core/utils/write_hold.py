"""The `approve_held_write` tool: ask the user about a request the write relay holds.

On a stack that runs the write relay, the relay is the agent's only network
path to each host it relays. It forwards a GET or HEAD and holds every other
request, answering 428 with the held request's `pending_id` and SHA-256, so
nothing reaches the host when the code sends it. The model then calls this
tool. anton reads the held request from the relay's control address
(`write_relay_url`), shows the relay's card text on an Approve or Cancel card
whose question id names the held request, and on Approve waits for the relay
to send it.

anton never makes the relay send: it only reads and cancels. The recording
proxy signs the approval the relay checks, and only for the prompt Cowork
streamed under that question id, compared with the relay's card text byte
for byte. So the card's prompt is the relay's text exactly: nothing added,
removed or scrubbed.

A cell's own check (`scratchpad.hold_unapproved_write`) leaves out a request
the relay holds (`held_by_relay`), so one request raises one card. The
exception is a cell the check can't read that keeps its "can't be checked"
card (under `write_approval_unchecked` `all` always; under `own` and `off`
see `scratchpad._unchecked_hold_dropped`): its request then raises the
relay's card as well. Under `own` and `off`, a write inside code the check
can't read may get no card of its own: the relay holds it only when it sends
a method other than GET or HEAD to a host the relay holds, and nothing holds
any other. So `own` and `off` apply only while the relay holds every listed
write, and anton uses `all` otherwise (`unchecked_mode`).
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import TYPE_CHECKING, Literal, NamedTuple, get_args

import httpx2 as httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from anton.core.interaction.elicit import AskOption
from anton.core.settings import UncheckedMode
from anton.core.tools.registry import ToolOutcome
from anton.core.utils.scratchpad import RefusalCause, ask_approval_choice, refusal_why

if TYPE_CHECKING:
    from collections.abc import Sequence

    from anton.core.session import ChatSession
    from anton.core.utils.write_check import HttpWrite, HttpWriteRule

logger = logging.getLogger(__name__)

# The relay is a sibling container on an internal network: one that doesn't
# answer within these isn't answering.
RELAY_TIMEOUT = httpx.Timeout(5.0, connect=2.0)
# A held request's card shows a body of at most 64 KiB, each character at
# most nine bytes once escaped for the card and for JSON, and the host's
# answer at most 16 KiB.
MAX_REPLY_BYTES = 2 * 1024 * 1024
# After Approve, how often anton reads the held request and for how long.
# The recording proxy posts its approval once Cowork accepts the answer, and
# the approval is good for 120 seconds, so a request still pending at the
# limit is cancelled before a late approval could send it.
POLL_INTERVAL_S = 0.5
POLL_LIMIT_S = 90.0

PENDING_ID = re.compile(r"[0-9a-f]{32}")
# A host and an optional port, as an entry of `write_relay_hosts` and an
# `http://` URL write them. Anything else, such as user info, a percent
# escape, a backslash or a part the code fills in when it runs, is no match.
_AUTHORITY = r"([a-z0-9.-]+)(?::([0-9]{1,5}))?"
_RELAY_ENTRY = re.compile(_AUTHORITY, re.IGNORECASE)
_HTTP_URL = re.compile(r"http://" + _AUTHORITY + r"(?=[/?#]|\Z)", re.IGNORECASE)
# A rule's `http://` address up to its path. In a rule's glob `?` and `*`
# are wildcards, not a query, so a host or port with one is no match.
_RULE_AUTHORITY = re.compile(r"http://" + _AUTHORITY + r"(?:/|\Z)", re.IGNORECASE)

HeldState = Literal["pending", "sending", "sent", "failed", "unknown", "cancelled", "expired"]
# The states after which the relay never sends the request.
_DONE: frozenset[str] = frozenset({"sent", "failed", "unknown", "cancelled", "expired"})
# What `_cancel` returns when the relay gave no answer to the cancel.
_UNCONFIRMED = "unconfirmed"


def _host_key(host: str, port: str | None) -> str | None:
    """`host:port`, lowercased, port 80 when none is written; None for a port out of range."""
    number = int(port) if port else 80
    return f"{host.lower()}:{number}" if 0 < number < 65536 else None


def parse_relay_hosts(text: str) -> frozenset[str]:
    """The `host:port`s in the `write_relay_hosts` setting, lowercased:
    entries separated by newlines or commas, an entry without a port meaning
    port 80. A bad entry is skipped with a WARNING that names it."""
    hosts: set[str] = set()
    for entry in (e.strip() for e in re.split(r"[\n,]", text)):
        if not entry:
            continue
        match = _RELAY_ENTRY.fullmatch(entry)
        key = _host_key(match[1], match[2]) if match else None
        if key is None:
            logger.warning("write approval: skipped the write relay host entry %r: an entry is host:port", entry)
            continue
        hosts.add(key)
    return frozenset(hosts)


def relayed_host(url: str) -> str | None:
    """The `host:port` an `http://` URL sends to, lowercased, port 80 when
    none is written; None for any other URL, and for one whose host or port
    the code fills in when it runs."""
    match = _HTTP_URL.match(url)
    return _host_key(match[1], match[2]) if match else None


# The methods the relay forwards without holding them.
_FORWARDED = frozenset({"GET", "HEAD"})


def held_by_relay(write: HttpWrite, hosts: frozenset[str]) -> bool:
    """Whether the write relay holds `write`: it writes out a method other
    than GET or HEAD, which the relay forwards, and an `http://` URL to one
    of `hosts`. A method or an address the code picks when it runs could be
    any, so the cell's check keeps it."""
    return (
        write.method_code is None
        and write.method not in _FORWARDED
        and write.url_code is None
        and relayed_host(write.url) in hosts
    )


def unchecked_mode(
    value: UncheckedMode, *, relay_url: str | None, relayed_hosts: frozenset[str],
    http_rules: Sequence[HttpWriteRule],
) -> UncheckedMode:
    """The `write_approval_unchecked` value a session applies. Under `own`
    and `off` a write inside code the check can't read may get no card of
    its own, so they apply only while the write relay holds every write the
    operator lists: `relay_url` is set, the relay holds a host, and each of
    `http_rules` names one method other than GET or HEAD (not `*`, since
    the relay forwards a GET or HEAD) and an `http://` address, with no
    wildcard in its host or port, whose `host:port` is among
    `relayed_hosts` (`relayed_host`). Otherwise it is
    `all`, with one WARNING that names what is missing. Any value but `own`
    or `off` is `all`."""
    if value == "all" or value not in get_args(UncheckedMode):
        return "all"
    if relay_url is None:
        logger.warning("write approval: ANTON_WRITE_APPROVAL_UNCHECKED falls back to all: own and off need "
                       "the write relay, and ANTON_WRITE_RELAY_URL is unset")
    elif not relayed_hosts:
        logger.warning("write approval: ANTON_WRITE_APPROVAL_UNCHECKED falls back to all: own and off need "
                       "the write relay to hold the listed writes, and ANTON_WRITE_RELAY_HOSTS names no host")
    elif any(rule.method == "*" or rule.method in _FORWARDED or not _RULE_AUTHORITY.match(rule.url_glob)
             or relayed_host(rule.url_glob) not in relayed_hosts for rule in http_rules):
        logger.warning("write approval: ANTON_WRITE_APPROVAL_UNCHECKED falls back to all: own and off need "
                       "the write relay to hold the listed writes, and an ANTON_WRITE_APPROVAL_HTTP rule names "
                       "GET, HEAD or * as its method, or an address that is not an http:// address of a host in "
                       "ANTON_WRITE_RELAY_HOSTS")
    else:
        return value
    return "all"


class _Wire(BaseModel):
    # The relay may add fields; anton reads the ones it knows. A reply's
    # values stay out of error text, since the warnings log these errors.
    model_config = ConfigDict(extra="ignore", frozen=True, hide_input_in_errors=True)


class HeldResult(_Wire):
    """The host's answer to a request the relay sent: its status, and its
    body as UTF-8 text, at most 16 KiB of it."""

    status: int
    body: str
    truncated: bool
    content_type: str


class HeldRequest(_Wire):
    """A request the relay holds, as `GET /held/<pending_id>` answers."""

    pending_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    # The same lowercase hex the recording proxy parses out of the question id.
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    host: str
    method: str
    card_text: str
    state: HeldState
    expires_at: int
    result: HeldResult | None = None


class _CancelReply(_Wire):
    state: str


class _Reply(NamedTuple):
    status: int
    body: bytes


class RelayUnavailable(Exception):
    """The relay gave no answer anton can use: unreachable, too slow, or a
    reply that isn't what it should be."""


class WriteRelay:
    """The relay's control address: read a held request, or cancel it."""

    def __init__(self, url: str, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        # trust_env=False: the relay is a sibling container on an internal
        # network, never behind the egress proxy a deployment may set.
        self._client = httpx.AsyncClient(
            base_url=url.rstrip("/"), timeout=RELAY_TIMEOUT, trust_env=False, transport=transport,
        )

    async def __aenter__(self) -> WriteRelay:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self._client.aclose()

    async def held(self, pending_id: str) -> HeldRequest | None:
        """The held request, or None when the relay holds none by that id."""
        reply = await self._call("GET", f"/held/{pending_id}")
        if reply.status == 404:
            return None
        if reply.status != 200:
            raise RelayUnavailable(f"the relay answered {reply.status}")
        try:
            held = HeldRequest.model_validate_json(reply.body)
        except ValidationError as exc:
            raise RelayUnavailable("the relay's answer isn't a held request") from exc
        if held.pending_id != pending_id:
            raise RelayUnavailable("the relay answered for another held request")
        return held

    async def cancel(self, pending_id: str) -> str | None:
        """The held request's state after the cancel: `cancelled`, or the
        state it was already in when it wasn't pending. None when the relay
        holds none by that id."""
        reply = await self._call("POST", f"/held/{pending_id}/cancel")
        if reply.status == 404:
            return None
        if reply.status not in (200, 409):
            raise RelayUnavailable(f"the relay answered {reply.status}")
        try:
            return _CancelReply.model_validate_json(reply.body).state
        except ValidationError as exc:
            raise RelayUnavailable("the relay's answer to the cancel has no state") from exc

    async def _call(self, method: str, path: str) -> _Reply:
        try:
            async with self._client.stream(method, path) as response:
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    body += chunk
                    if len(body) > MAX_REPLY_BYTES:
                        raise RelayUnavailable("the relay answered more than anton reads")
                return _Reply(status=response.status_code, body=bytes(body))
        except httpx.TimeoutException as exc:
            raise RelayUnavailable("the relay gave no answer in time") from exc
        except httpx.HTTPError as exc:
            raise RelayUnavailable(f"the relay could not be reached ({type(exc).__name__})") from exc


async def handle_approve_held_write(session: ChatSession, tc_input: dict) -> ToolOutcome:
    """The `approve_held_write` tool. The id is checked before any request,
    so the model's text never reaches the relay's path."""
    pending_id = tc_input.get("pending_id")
    if not isinstance(pending_id, str) or not PENDING_ID.fullmatch(pending_id):
        return _outcome(
            "Not asked: pending_id must be the 32 lowercase hex characters of the pending_id in the "
            "host's 428 held_for_approval reply. Nothing was sent.",
        )
    url = getattr(session, "_write_relay_url", None)
    if not isinstance(url, str):
        return _outcome("Not asked: this session has no write relay. Nothing was sent.")
    async with WriteRelay(url) as relay:
        return await approve_held_write(session, relay, pending_id=pending_id)


async def _finish_cancel(relay: WriteRelay, pending_id: str) -> str | None:
    """Keep cancelling a held request through repeated Stops before `WriteRelay.__aexit__`
    closes the HTTP client underneath it."""
    pending = asyncio.ensure_future(_cancel(relay, pending_id))
    while not pending.done():
        try:
            await asyncio.shield(pending)
        except asyncio.CancelledError:
            continue
    return pending.result()


_UNCERTAIN_UNREADABLE = (
    "Not confirmed: an earlier call for this held request couldn't confirm its cancel with the write relay, and "
    "anton {why}. It may have been sent. The write records show whether it was. Don't send it again or make the "
    "change another way: tell the user."
)


def _uncertain_held_ids(session: ChatSession) -> set[str]:
    """Held request ids for which an earlier call may have streamed a card whose
    cancel was not confirmed, so a later call must never claim 'Nothing was sent'."""
    ids = getattr(session, "_uncertain_held_write_ids", None)
    if not isinstance(ids, set):
        ids = set()
        try:
            setattr(session, "_uncertain_held_write_ids", ids)
        except AttributeError:
            pass
    return ids


async def approve_held_write(
    session: ChatSession,
    relay: WriteRelay,
    *,
    pending_id: str,
    poll_interval_s: float = POLL_INTERVAL_S,
    poll_limit_s: float = POLL_LIMIT_S,
) -> ToolOutcome:
    """Ask the user about one held request, and report what came of it.

    Every outcome is ok=True, as the cell gate's refusals are: a held
    request the user doesn't approve is their decision, not a tool failure,
    and the error streak's nudge would send the model to try another way.
    """
    uncertain_ids = _uncertain_held_ids(session)
    prior_uncertain = pending_id in uncertain_ids
    try:
        held = await relay.held(pending_id)
    except RelayUnavailable as exc:
        _log(pending_id, "relay unavailable")
        if prior_uncertain:
            return _outcome(_UNCERTAIN_UNREADABLE.format(why=f"couldn't read it from the write relay ({exc})"))
        return _outcome(
            f"Not asked: anton couldn't read the held request from the write relay ({exc}). Nothing was "
            "sent; the relay drops the request when it expires.",
        )
    if held is None:
        if prior_uncertain:
            return _outcome(_UNCERTAIN_UNREADABLE.format(why="the write relay no longer knows it"))
        return _outcome("That held request is unknown or expired; nothing was sent.")
    if held.state != "pending":
        return _outcome(
            f"The {_request(held)} isn't waiting for approval any more. {_state_text(held)}",
        )
    if held.expires_at < time.time() + _answer_window(session, poll_limit_s):
        return await _too_late_to_ask(relay, held, prior_uncertain=prior_uncertain)
    try:
        choice = await ask_approval_choice(
            session, held.card_text,
            options=(AskOption(value="approve", label="Approve", detail="Send this request once"),),
            cancel_detail="Drop the request, and nothing is sent",
            log_label="held write approval",
            question_id=f"write:held:{held.pending_id}:{held.sha256}",
            summary=f"send the {_request(held)}",
        )
    except asyncio.CancelledError:
        # The turn stopped with the card open. Drop the request now rather
        # than let it hold one of the relay's slots until it expires; a late
        # answer reaches no open question, so nothing can approve it.
        await _finish_cancel(relay, pending_id)
        raise
    if choice.cause is not None:
        _log(pending_id, choice.cause)
        outcome = await _drop_unapproved(relay, held, choice.cause, prior_uncertain=prior_uncertain)
        if outcome.reason == "":
            uncertain_ids.add(pending_id)
        else:
            uncertain_ids.discard(pending_id)
        return outcome
    return await _await_send(
        relay, held, poll_interval_s=poll_interval_s, poll_limit_s=poll_limit_s, uncertain_ids=uncertain_ids,
    )


def _answer_window(session: ChatSession, poll_limit_s: float) -> float:
    """The seconds a held request must stay pending for its card: the time
    the user has to answer, when the elicitor sets one, and the wait for
    the relay to send it."""
    timeout = getattr(getattr(session, "elicitor", None), "timeout_s", None)
    return (timeout if isinstance(timeout, (int, float)) else 0) + poll_limit_s


async def _too_late_to_ask(
    relay: WriteRelay, held: HeldRequest, *, prior_uncertain: bool = False,
) -> ToolOutcome:
    """Cancel a held request that would expire before the user could answer
    its card and the relay send it, so an Approve can't come too late."""
    state = await _cancel(relay, held.pending_id)
    if state not in (None, "cancelled", "expired", _UNCONFIRMED):
        return await _moved_on(relay, held, f"The {_request(held)} isn't waiting for approval any more.")
    if state == _UNCONFIRMED:
        if prior_uncertain:
            return _uncancelled(held, "timeout")
        # No card was streamed, so no approval exists to send it.
        _log(held.pending_id, "expires before a card could be answered, the cancel failed")
        dropped = ". anton asked the write relay to cancel it and got no answer, so it expires unsent"
    else:
        _log(held.pending_id, "expires before a card could be answered, cancelled")
        dropped = ", so anton cancelled it"
    return _outcome(
        f"Not asked: the {_request(held)} expires before the user could answer a card and the write relay "
        f"send it{dropped}. Nothing was sent. Send the request again for a fresh pending_id, then call "
        "approve_held_write with that one.",
    )


async def _drop_unapproved(
    relay: WriteRelay, held: HeldRequest, cause: RefusalCause, *, prior_uncertain: bool = False,
) -> ToolOutcome:
    """Cancel a held request whose card closed with no approval, and report
    it. Cowork may have taken an Approve just before the question failed or
    timed out, so a relay that answers with a later state is reported as it
    stands."""
    state = await _cancel(relay, held.pending_id)
    if state in (None, "cancelled", "expired"):
        return _refusal(held, cause)
    if state == _UNCONFIRMED:
        # A question that failed or timed out — or a repeat call for a request
        # whose earlier card ended uncertain — can have an approval in flight.
        if cause in ("error", "timeout") or prior_uncertain:
            return _uncancelled(held, cause)
        return _refusal(held, cause)
    return await _moved_on(
        relay, held,
        f"anton saw no approval for the {_request(held)} ({refusal_why(cause)}), but the write relay had "
        "already taken one.",
    )


async def _moved_on(relay: WriteRelay, held: HeldRequest, lead: str) -> ToolOutcome:
    """A held request the relay moved past pending, read again for what came of it."""
    try:
        current = await relay.held(held.pending_id)
    except RelayUnavailable:
        current = None
    if current is None or current.state == "pending":
        _log(held.pending_id, "the relay can't say what came of it")
        return _outcome(
            f"{lead} The write relay can't say what came of it now. The write records show whether it was "
            "sent. Don't send it again: tell the user.",
        )
    _log(held.pending_id, current.state)
    return _outcome(f"{lead} {_state_text(current)}")


def _uncancelled(held: HeldRequest, cause: RefusalCause) -> ToolOutcome:
    """A held request with no approval anton saw, which the relay may still
    have taken, and whose cancel failed."""
    _log(held.pending_id, f"{cause}, the cancel failed")
    return _outcome(
        f"Not confirmed: anton saw no approval for the {_request(held)} ({refusal_why(cause)}), and couldn't "
        "confirm the cancel with the write relay. The write records show whether it was sent; the relay drops "
        "a held request no approval reaches when it expires. Don't send it again or make the change another "
        "way: tell the user.",
    )


async def _await_send(
    relay: WriteRelay, held: HeldRequest, *, poll_interval_s: float, poll_limit_s: float,
    uncertain_ids: set[str] | None = None,
) -> ToolOutcome:
    """After Approve: read the held request until the relay is done with it,
    or the limit passes. A request still pending then is cancelled, since no
    approval reached the relay."""
    approved = f"The user approved the {_request(held)}."
    loop = asyncio.get_running_loop()
    deadline = loop.time() + poll_limit_s
    last = held
    while True:
        try:
            await asyncio.sleep(poll_interval_s)
            try:
                current = await relay.held(held.pending_id)
            except RelayUnavailable:
                # One missed read; the next may answer.
                current = last
        except asyncio.CancelledError:
            # Turn stopped while waiting for approval to reach the relay:
            # cancel a still-pending request so a late signed approval does
            # not send the write after Stop.
            if last.state == "pending":
                if await _finish_cancel(relay, held.pending_id) == _UNCONFIRMED and uncertain_ids is not None:
                    uncertain_ids.add(held.pending_id)
            raise
        if current is None:
            return _unconfirmed(held, approved)
        last = current
        if current.state in _DONE:
            return _approved_outcome(current, approved)
        if loop.time() >= deadline:
            break
    if last.state == "sending":
        return _approved_outcome(last, approved)
    return await _cancel_unapproved(
        relay, held, approved=approved, poll_limit_s=poll_limit_s, uncertain_ids=uncertain_ids,
    )


async def _cancel_unapproved(
    relay: WriteRelay, held: HeldRequest, *, approved: str, poll_limit_s: float,
    uncertain_ids: set[str] | None = None,
) -> ToolOutcome:
    """Cancel a request no approval reached within the limit, and report it.
    An approval that lands just before the cancel wins: the relay answers
    with the state it moved to, and anton reports what came of it instead."""
    try:
        state = await relay.cancel(held.pending_id)
    except RelayUnavailable:
        _log(held.pending_id, "approved, not sent in time, the cancel failed")
        if uncertain_ids is not None:
            uncertain_ids.add(held.pending_id)
        return _outcome(
            f"{approved} But the write relay didn't report it sent within {poll_limit_s:g} seconds, and "
            "anton couldn't cancel it. The write records show whether it was sent; the relay drops a held "
            "request no approval reaches when it expires. Don't send it again: tell the user.",
        )
    if state == "cancelled":
        _log(held.pending_id, "approved, no approval reached the relay, cancelled")
        return _outcome(
            f"{approved} But no approval reached the write relay within {poll_limit_s:g} seconds, so anton "
            "cancelled the held request. Nothing was sent. Tell the user the change wasn't made.",
        )
    try:
        current = await relay.held(held.pending_id) if state is not None else None
    except RelayUnavailable:
        current = None
    if current is None or current.state == "pending":
        return _unconfirmed(held, approved)
    return _approved_outcome(current, approved)


def _approved_outcome(current: HeldRequest, approved: str) -> ToolOutcome:
    """An approved request the relay sent, is sending, or is done with."""
    _log(current.pending_id, f"approved, {current.state}")
    return _outcome(f"{approved} {_state_text(current)}")


def _unconfirmed(held: HeldRequest, approved: str) -> ToolOutcome:
    """An approved request the relay no longer reports on."""
    _log(held.pending_id, "approved, the relay no longer holds it")
    return _outcome(
        f"{approved} The write relay no longer holds it, so anton can't confirm what came of it. The write "
        "records show whether it was sent. Don't send it again: tell the user.",
    )


def _request(held: HeldRequest) -> str:
    return f"held {held.method} request to {held.host}"


def _state_text(held: HeldRequest) -> str:
    """What came of a request the relay isn't holding for approval any more, for the model."""
    if held.state == "sent":
        result = held.result
        if result is None:
            return "The write relay sent it once."
        cut = ", cut at 16 KiB" if result.truncated else ""
        return (
            f"The write relay sent it once, and the host answered {result.status} "
            f"({result.content_type or 'no content type'}{cut}):\n\n{result.body}"
        )
    if held.state == "sending":
        return (
            "The write relay is sending it but hasn't confirmed the outcome. The write records will show "
            "it. Don't send it again."
        )
    if held.state == "failed":
        return "The write relay couldn't reach the host, so nothing was sent."
    if held.state == "unknown":
        return (
            "The write relay started sending it, but the connection broke or timed out, so it isn't known "
            "whether the host made the change. The write records show what the relay knows. Don't send it "
            "again: tell the user."
        )
    if held.state == "cancelled":
        return "It was cancelled before it was sent. Nothing was sent."
    return "It expired before it was sent. Nothing was sent."


# What the refusal tells the model to tell the user, as `scratchpad._NEXT`
# says it for a step. anton cancels a request no one approved
# (`_drop_unapproved`). So after a card no one answered in time, this one or
# an earlier one in the turn, the user asks again when they can answer one.
_ASK_AGAIN = (
    "Tell the user what the request would change, that no one approved it in time so it wasn't sent, and "
    "that they can ask again when they can answer the approval card."
)
_NEEDS_APPROVAL = "Tell the user what the request would change and that it needs their approval."
_NEXT: dict[RefusalCause, str] = {
    "cancelled": _NEEDS_APPROVAL,
    "timeout": _ASK_AGAIN,
    "unavailable": _NEEDS_APPROVAL,
    "error": _NEEDS_APPROVAL,
    "unanswered_earlier": _ASK_AGAIN,
}


def _refusal(held: HeldRequest, cause: RefusalCause) -> ToolOutcome:
    """The cell gate's refusal (`scratchpad._refusal`), for a held request.
    reason=write_not_approved, so the turn's report lists the step as one
    that did nothing."""
    return ToolOutcome(
        content=(
            f"Not sent: the {_request(held)} needs the user's approval, and "
            f"{refusal_why(cause)}. Nothing was sent. The user didn't approve this change, so it must not be "
            "made another way: don't send the request again, rewrite the cell, build the URL at run time, or "
            f"use another tool for it. {_NEXT[cause]}"
        ),
        ok=True,
        reason="write_not_approved",
    )


def _outcome(content: str) -> ToolOutcome:
    # ok=True, and no reason: only a refusal carries one (`_refusal`).
    return ToolOutcome(content=content, ok=True)


async def _cancel(relay: WriteRelay, pending_id: str) -> str | None:
    """Cancel a held request: the relay's answer (`cancelled`, or the state
    the request was already in), None when it holds none by that id, or
    `_UNCONFIRMED` when the cancel failed, which is logged."""
    try:
        return await relay.cancel(pending_id)
    except RelayUnavailable as exc:
        logger.warning("write approval: held request %s: the cancel failed (%s)", pending_id, exc)
        return _UNCONFIRMED


def _log(pending_id: str, outcome: str) -> None:
    # WARNING, as the cell gate logs its decisions: hosts log at WARNING by
    # default. The id and the outcome only, never the card or the answer.
    logger.warning("write approval: held request %s: %s", pending_id, outcome)
