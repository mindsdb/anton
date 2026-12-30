"""Mid-turn human interaction: value types, the elicitor strategy, and the
single code path every question takes.

Replaces the narrower ``selection.py``. Two question kinds share one
contract: ``kind="choice"`` (the ``ask_user`` tool — published to the host
so a GUI can render buttons) and ``kind="path"`` (the ``select_path`` tool
— rendered by the elicitor itself, since cowork has no file-browser
widget yet). An elicitor may also list ``APPROVAL_KIND``, which takes the
host-built approval cards (``ApprovalRequest``) and no other question.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from anton.core.llm.provider import (
    StreamAskUser,
    StreamAskUserAnswered,
    StreamTaskProgress,
)

__all__ = [
    "APPROVAL_KIND",
    "GUI_ANSWER_HINT",
    "MAX_QUESTIONS_PER_TURN",
    "AskAnswer",
    "AskOption",
    "AskRequest",
    "Elicitor",
    "asks_approvals",
    "elicit",
    "validate_answer",
    "validate_request",
]

# An elicitor capability, listed in `supported_kinds` beside the question
# kinds. An elicitor that lists it takes every approval card
# (`ApprovalRequest`: the write gate's, the write relay's, the browser step's
# and the live app's launch and replacement cards) and no other question: not
# the model's `ask_user`, the browser hand-over, the "keep going past a limit"
# question or the file picker's confirmation. A host lists it without "choice"
# for a turn nobody is known to be watching, so a person who opens the run can
# still approve a held write while every other question is refused at once.
# An elicitor that lists "choice" takes approval cards too. Approval cards keep
# `kind="choice"`, which is what hosts render; this names a capability, not a
# request kind.
#
# List it only on a session with write approval on: only the write gate
# remembers an unanswered card (`WriteGate.unanswered`) and refuses the turn's
# later cards without asking, so without it each card waits out its timeout.
#
# cowork-server reads this constant by name
# (`cowork/harnesses/anton_harness/harness.py`), so renaming it turns the
# capability off there.
APPROVAL_KIND = "approval"

# Shared across the outer agent and any sub-agent: the user does not care
# which layer is interrupting them. Every question kind draws on this same
# budget — a `select_path` picker spends it too — so "8 questions per turn"
# is not "8 `ask_user` calls per turn". Raised from 3 to 8 for the artifact
# pipeline: its brief phase (show the brief, then up
# to two revise cycles) reserves 3 of these for itself so the confirm step is
# not a one-shot — see generate_artifact/state.py's PHASE2_RESERVED_QUESTIONS.
#
# A write approval card is the one question outside this budget
# (`elicit(..., counted=False)`): the write gate asks it, not the model, so it
# spends none of the model's questions.
MAX_QUESTIONS_PER_TURN = 8

# One option is nothing to choose; thirty buttons is a UI failure and the
# model should narrow the question instead. Twenty leaves room for one compact
# form whose options are named by row (`length:30`, `shape:16:9`; ENG-6108),
# which cowork draws as rows and older clients as a list.
MIN_OPTIONS = 2
MAX_OPTIONS = 20
# A host-built approval card (`ApprovalRequest`) may offer more: room for
# fifteen of a person's apps plus Cancel.
MAX_APPROVAL_OPTIONS = 16

# The `answer_hint` of every host that renders a question as a card with
# buttons, a free-form input and a Skip control (cowork desktop and web).
GUI_ANSWER_HINT = (
    "The user sees the options as clickable buttons and may also type a "
    "free-form answer, or skip the question entirely."
)


@dataclass(frozen=True, slots=True)
class AskOption:
    """One selectable answer.

    ``value`` is what goes back to the LLM, ``label`` is what the user sees.
    ``kind`` ("file" | "folder" | "") drives the picker icon for path
    questions — a mixed listing would otherwise be indistinguishable.
    """

    value: str
    label: str
    detail: str = ""
    kind: str = ""
    style: str = "default"  # default | primary | destructive


@dataclass(frozen=True, slots=True)
class AskRequest:
    """A question awaiting a human answer.

    ``timeout_s`` is a deployment concern: the elicitor declares it and the
    caller stamps it here, so the published event can carry it.
    """

    prompt: str
    kind: str = "choice"  # "choice" | "path"
    timeout_s: int | None = None
    # kind="choice"
    options: tuple[AskOption, ...] = ()
    select: str = "one"  # "one" | "many"
    allow_custom: bool = True
    # The value of one of `options`, chosen when the user presses Enter
    # with no input instead of picking. Empty string (default) means "no
    # default" — a blank answer is `cancelled`, as it always was. Only
    # meaningful for orchestrator code that builds `AskRequest` directly
    # (`ask_user`'s own JSON schema has no way to set this — the LLM never
    # picks a default on the human's behalf).
    default_value: str = ""
    # When `prompt` already explains the choice in prose (e.g. a PRD brief
    # ending in its own "continue, or changes?" sentence), the numbered
    # option list and the elicitor's descriptive input caption are pure
    # repetition — this asks renderers to skip both and show a minimal
    # input point instead. Off by default: most `ask_user`/`select_path`
    # questions genuinely need the list (e.g. "which database?"), so this
    # is opt-in per request, not a global rendering change.
    compact: bool = False
    # kind="path"
    path_mode: str = "pick"  # "pick" | "browse"
    path_kind: str = "any"  # "file" | "folder" | "any"
    root: str = ""


@dataclass(frozen=True, slots=True)
class ApprovalRequest(AskRequest):
    """A host-built single-choice approval, with room for fifteen apps and Cancel.

    Model questions remain AskRequest and keep MAX_OPTIONS. Approval callers
    cannot supply a default or accept free text in place of a chosen action.
    """

    allow_custom: bool = False
    # The change in one line, such as "delete `report.pdf`", for a host that
    # reports an unanswered card after the turn, as a scheduled run's record
    # does. Empty where the card has no short form or its words could hold
    # what the person typed.
    summary: str = ""


@dataclass(frozen=True, slots=True)
class AskAnswer:
    """The outcome of one question.

    ``unavailable`` and ``limit`` are internal: callers map them onto their
    own error shape and they never reach the user. ``values`` and ``text``
    may both be set — picking two options and adding a third by hand is a
    legitimate answer to a multi-select question.
    """

    # `error` appears only on the retirement event emitted when the elicitor's
    # ask() raises; elicit() re-raises rather than returning it.
    status: str  # answered | cancelled | timeout | unavailable | limit | error
    values: tuple[str, ...] = ()
    text: str = ""


class Elicitor(Protocol):
    """Strategy for surfacing a question and awaiting the answer.

    A Protocol on purpose: hosts satisfy it by shape. ``begin`` opens the
    answer channel, ``ask`` waits, ``end`` closes it — the three are paired
    by ``elicit()``, never by the implementation.

    ``supported_kinds`` lists what the elicitor takes: "choice" (every
    published question, approval cards included), "path" (a file picker), or
    ``APPROVAL_KIND`` (approval cards only, for a turn nobody is known to be
    watching).
    """

    supported_kinds: tuple[str, ...]
    answer_hint: str  # appended to ask_user's description
    timeout_s: int | None

    async def begin(self, question_id: str, request: AskRequest) -> None: ...

    async def ask(self, question_id: str, request: AskRequest) -> AskAnswer: ...

    async def end(self, question_id: str) -> None: ...


def asks_approvals(*, elicitor: Elicitor | None) -> bool:
    """Whether *elicitor* takes approval cards: it lists "choice" or
    ``APPROVAL_KIND``. A tool whose only question is an approval card is
    offered on this; a tool that asks its own question reads "choice"."""
    if elicitor is None:
        return False
    return "choice" in elicitor.supported_kinds or APPROVAL_KIND in elicitor.supported_kinds


def validate_request(request: AskRequest) -> bool:
    """Whether *request* is well-formed enough to show to a human.

    Lives here rather than in the tool handler because the orchestrator
    builds requests in Python and calls ``elicit()`` directly: a check that
    sits in one caller is a check the other caller does not get.
    """
    if not (request.prompt or "").strip():
        return False
    limit = MAX_OPTIONS
    if isinstance(request, ApprovalRequest):
        if request.kind != "choice" or request.select != "one" or request.allow_custom or request.default_value:
            return False
        limit = MAX_APPROVAL_OPTIONS
    if request.kind != "choice":
        return True
    if not MIN_OPTIONS <= len(request.options) <= limit:
        return False
    if request.select not in ("one", "many"):
        return False
    values = [option.value for option in request.options]
    if any(not value for value in values):
        return False
    if request.default_value and request.default_value not in values:
        return False
    return len(set(values)) == len(values)


def validate_answer(
    request: AskRequest, values: Sequence[str], text: str
) -> str | None:
    """Why *values* / *text* is not an acceptable answer to *request*, or None.

    Lives next to `validate_request` so every host that takes answers from
    outside the process (the cloud pod today) applies the same rules. There
    is one reason on purpose: the user only needs to know the answer was not
    accepted, and a host maps it onto its own error shape.
    """
    if not values and not text:
        return "invalid_option"
    offered = {option.value for option in request.options}
    if any(value not in offered for value in values):
        return "invalid_option"
    if len(set(values)) != len(values):
        return "invalid_option"
    if request.select == "one" and len(values) > 1:
        return "invalid_option"
    if text and not request.allow_custom:
        return "invalid_option"
    return None


async def elicit(
    session, question_id: str, request: AskRequest, *, counted: bool = True,
) -> AskAnswer:
    """Ask *request* and wait for the answer. The only path a question takes.

    Called by the ``ask_user`` / ``select_path`` handlers and directly by
    orchestrator code in ``generate_artifact``. Everything that decides
    "there will be no question" happens before ``begin()``, so a card is
    never published for a question that cannot be answered.

    ``counted=False`` asks outside ``MAX_QUESTIONS_PER_TURN``: neither
    refused by it nor spending it.
    """
    elicitor = getattr(session, "elicitor", None)
    if elicitor is None:
        return AskAnswer(status="unavailable")
    # An approval card also reaches an elicitor that lists APPROVAL_KIND
    # without "choice"; every other question needs its own kind listed.
    # APPROVAL_KIND names a capability, never a request kind: a request whose
    # kind is APPROVAL_KIND would publish no card, so it is refused here.
    approval = isinstance(request, ApprovalRequest) and APPROVAL_KIND in elicitor.supported_kinds
    own_kind = request.kind != APPROVAL_KIND and request.kind in elicitor.supported_kinds
    if not (approval or own_kind):
        return AskAnswer(status="unavailable")
    if not validate_request(request):
        return AskAnswer(status="unavailable")
    # Only published kinds need a live stream. A path picker renders in the
    # terminal, so gating it on the emitter would break select_path in every
    # host that has none — including the non-streaming turn().
    if request.kind == "choice" and session.emitter is None:
        return AskAnswer(status="unavailable")
    # Checked before begin(): if this ran after, a question over budget would
    # still open a channel and publish a card that can never be answered —
    # nothing emits StreamAskUserAnswered to retire it, and the "expired"
    # state does not apply while the run is still alive.
    if counted:
        if session.question_count >= MAX_QUESTIONS_PER_TURN:
            return AskAnswer(status="limit")
        session.question_count += 1

    # begin() sits outside the try/finally on purpose: if it fails there is
    # no channel to end, so end() must not run. The budget above is
    # intentionally consumed even if this then fails — a future editor
    # should not "fix" that by decrementing it back.
    #
    # It also has to run before anything below it: if an answer arrived
    # before the channel existed, the host would 404 it, the frontend would
    # leave answer mode, and the turn would hang until the timeout.
    await elicitor.begin(question_id, request)  # open the channel FIRST
    watcher = getattr(session, "escape_watcher", None)
    # The turn's model-call tracker: while a question waits on the user, no
    # host may report a model wait, so the question's own timeout decides.
    calls = getattr(session, "model_calls", None)
    started = time.monotonic()
    try:
        if calls is not None:
            calls.question_opened()
        if watcher is not None:
            # Paused before any emit so an emit() raising can't leave a
            # pause() unmatched by a resume().
            watcher.pause()
        # Stops the CLI spinner before anything is printed into it: Rich
        # Live is still running, so printed options would collide with the
        # spinner otherwise.
        await session.emit(StreamTaskProgress(phase="interactive", message=""))
        # Symmetric on purpose: retiring a card that was never published
        # would hand the host an "answered" event for an id it has never
        # seen. Path questions render in the terminal and publish nothing,
        # so they stay silent on both halves.
        published = request.kind == "choice"
        if published:
            await session.emit(StreamAskUser(id=question_id, request=request))
        try:
            answer = await elicitor.ask(question_id, request)
        except Exception:
            # A raising ask() still leaves a published card with live buttons,
            # and the turn continues (handle_ask_user does not catch, so this
            # only becomes a tool failure). The frontend retires a card on
            # StreamAskUserAnswered alone — its "expired" fallback keys on
            # there being no in-flight run, which is false here — so without
            # this the user clicks and gets a 404 for a question the agent has
            # already moved past. "error" is a pinned tool-result status, so
            # this needs no contract change.
            #
            # `Exception`, not `BaseException`: a cancellation unwinds the whole
            # run, and the frontend's no-in-flight-run fallback already retires
            # the card in that case.
            if published:
                await session.emit(
                    StreamAskUserAnswered(
                        id=question_id, answer=AskAnswer(status="error")
                    )
                )
            raise
        if published:
            await session.emit(StreamAskUserAnswered(id=question_id, answer=answer))
        return answer
    finally:
        session.answer_wait_s += time.monotonic() - started
        if calls is not None:
            calls.question_closed()
        if watcher is not None:
            watcher.resume()
        await elicitor.end(question_id)
