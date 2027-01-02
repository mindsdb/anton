from __future__ import annotations

import asyncio
import logging
import os
import re
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict

from anton.core.backends.sandbox import cell_sandbox_of, validate_pad_name
from anton.core.backends.send_guard import CellGuard, NamedSend, ReadCall, ReadLaunch
from anton.core.backends.user_text import SHOWN_LABEL
from anton.core.llm.prompts import ANTON_NOTE
from anton.core.llm.provider import usable_call_id
from anton.core.settings import UncheckedMode, WriteScope
from anton.core.tools.registry import ToolOutcome
from anton.core.utils.known_reads import HOLE
from anton.core.utils.write_check import (
    PACKAGE_FILE_SUFFIXES,
    CellWrites,
    EarlierCell,
    FileChange,
    HttpWrite,
    HttpWriteRule,
    OutsideSend,
    ProjectSnapshot,
    SnapshotLabel,
    SqlWrite,
    UncheckedCause,
    find_cell_writes,
    snapshot_project_files,
)
from anton.utils.datasources import _SCRUB_MARKER_PATTERN, scrub_output

if TYPE_CHECKING:
    from anton.core.backends.manager import ScratchpadManager
    from anton.core.interaction.elicit import AskOption
    from anton.core.session import ChatSession

logger = logging.getLogger(__name__)

# The reason a page-builder step carries when it did not run: an exec the
# write check would have held for a card, refused because the page builder
# only reads (`hold_unapproved_write`), or a reset or removal of a
# scratchpad, refused whatever the setting (`handle_scratchpad`).
WRITE_REFUSED_READ_ONLY = "write_refused_read_only"
# The reason a step carries when it changes more than its card could list, so nobody was asked.
WRITE_NOT_LISTED = "write_not_listed"
# Reasons a scratchpad exec result carries when its cell never ran, so a
# caller that records executed cells can tell them from a cell that did
# (`discovery.engine`, `generate_artifact.engine._run_loop` and the turn's
# hand-back report).
CELL_NOT_RUN_REASONS = frozenset(
    {"new_scratchpad_challenged", "write_not_approved", WRITE_REFUSED_READ_ONLY, WRITE_NOT_LISTED}
)

MISSING_CODE_MESSAGE = (
    "Scratchpad exec failed: the call arrived without a `code` argument (missing, null or "
    "not a string), so nothing ran. Put the cell's Python source in the `code` argument of "
    "the scratchpad call itself. Saying in your reply that you are writing or running "
    "something does not run it."
)
EMPTY_CODE_MESSAGE = (
    "Scratchpad exec failed: the `code` argument was empty. This usually "
    "means the code payload was too large and got truncated in transit. "
    "Do NOT retry the same large cell — instead write the output to disk in "
    "small append steps (open(path, 'a'), keep each cell's string under ~5KB), "
    "or generate the content inside the cell rather than passing a big literal."
)
_CODELESS_RESULTS = {
    "missing": (MISSING_CODE_MESSAGE, "scratchpad_missing_code"),
    "empty": (EMPTY_CODE_MESSAGE, "scratchpad_empty_code"),
}
# Present in every note below, so a result that already carries one is not
# nudged again (`ChatSession._select_resilience_nudge`).
CODELESS_NOTE_MARK = "ran no code because `code` was"


def codeless_kind(code: object) -> str | None:
    """"missing" or "empty" for an exec `code` that cannot run, None for one that can."""
    if not isinstance(code, str):
        return "missing"
    return None if code.strip() else "empty"


def count_codeless_execs(history: object, kind: str) -> int:
    """Answered scratchpad execs of `kind` in `history` since the last one that carried code.

    The per-turn error streak resets every turn and cowork-server builds a new
    ChatSession per message, so only the history shows earlier turns. Best
    effort: rows stored as text only, or tool results removed by compaction or
    summarisation, are not counted. A result marked `is_error` is anton's own
    answer to a call it never dispatched (a reply cut mid-call, a round past
    the time limit), so it neither counts nor resets.
    """
    if not isinstance(history, list):
        return 0
    kinds: dict[str, str | None] = {}
    count = 0
    for message in history:
        blocks = message.get("content") if isinstance(message, dict) else None
        if not isinstance(blocks, list):
            continue
        for block in blocks:
            if not isinstance(block, dict):
                continue
            tc_input = block.get("input")
            if (block.get("type") == "tool_use" and block.get("name") == "scratchpad"
                    and usable_call_id(block.get("id")) and isinstance(tc_input, dict)
                    and scratchpad_action(tc_input) == "exec"):
                kinds[block["id"]] = codeless_kind(tc_input.get("code"))
            elif (block.get("type") == "tool_result" and not block.get("is_error")
                    and usable_call_id(block.get("tool_use_id")) and block["tool_use_id"] in kinds):
                found = kinds[block["tool_use_id"]]
                if found is None:
                    count = 0
                elif found == kind:
                    count += 1
    return count


def codeless_exec_note(kind: str, *, repeat: bool) -> str:
    """The note for a code-less exec: a repeat in the conversation, or this call alone.

    Only a repeat of a missing `code` points at the model; an empty one is a
    payload lost in transit. No count in the text: the identical-call guard
    keys on the result text, and a changing number would hide a loop.
    """
    if kind == "missing" and repeat:
        exit_ = (
            "Either send the complete cell in `code` now, or stop and tell the user plainly "
            "that no code ran and that the current model is not passing code to the "
            "scratchpad tool, so switching to another model may help."
        )
    elif kind == "missing":
        exit_ = "Send the complete cell in `code`, or tell the user plainly that no code ran."
    else:
        exit_ = "Send a smaller, complete cell in `code`, or tell the user plainly that no code ran."
    calls = "Earlier scratchpad exec calls in this conversation" if repeat else "This scratchpad exec"
    return (
        f"\n\n{ANTON_NOTE} {calls} {CODELESS_NOTE_MARK} {kind}. Do not tell the user that "
        f"anything is being written, built or run. {exit_}"
    )


def _codeless_exec_outcome(session: ChatSession, kind: str, *, origin: CardOrigin) -> ToolOutcome:
    message, reason = _CODELESS_RESULTS[kind]
    # The page builder's own results never reach the chat history, so counting
    # there would pin the chat's failures on it.
    if origin == "chat" and count_codeless_execs(getattr(session, "_history", None), kind):
        message += codeless_exec_note(kind, repeat=True)
    return ToolOutcome(content=message, ok=False, reason=reason)


# Every `action` the scratchpad tool takes, in the order its schema lists them.
SCRATCHPAD_ACTIONS: tuple[str, ...] = ("exec", "view", "reset", "remove", "dump", "install")


def scratchpad_action(tc_input: dict) -> str:
    """The action a scratchpad call asks for.

    Tools go to the model without strict schemas, so a call can leave out
    `action`. One that carries `code` can only mean to run it, so it is an
    `exec`; one with neither gets "", which no action matches.
    """
    action = tc_input.get("action")
    if not action and tc_input.get("code"):
        return "exec"
    return action if isinstance(action, str) else ""


def fill_in_scratchpad_action(tc_input: dict) -> None:
    """Write the `exec` that `scratchpad_action` reads into a call that left
    `action` out, before the call is stored in history. A reader of the
    stored call then sees the action that ran: cowork-server rebuilds an
    earlier turn's cells from these rows and counts a step as a cell only
    when its `action` is `exec`. cowork-server's cell replay reads another
    field, the action the turn names on the call's `StreamToolResult`,
    which cowork-server stores as `tool_action`."""
    if not tc_input.get("action") and scratchpad_action(tc_input) == "exec":
        tc_input["action"] = "exec"


RefusalCause = Literal["cancelled", "timeout", "unavailable", "error", "unanswered_earlier"]
# Whose step a scratchpad call runs: the chat agent's, or the page builder's
# (`generate_artifact`), which only reads. Only the builder's own loops pass
# "page_builder"; nothing reads it from a tool call's input.
CardOrigin = Literal["chat", "page_builder"]
# What a logged decision says came of a held cell: "stopped" when the turn
# ended while its card waited, so no refusal went back to the model;
# "not_held_unchecked" when `write_approval_unchecked` let it run with no card;
# "refused_read_only" when a page-builder cell would have needed a card and
# was refused with none, or the page builder's reset or removal of a
# scratchpad was refused (`log_builder_pad_refusal`); "refused_too_long" when
# a step changes more than its card can list (`_too_long_refusal`).
DecisionStatus = RefusalCause | Literal["approved", "not_held", "not_held_unchecked", "stopped", "refused_read_only", "refused_too_long"]

_WHY = {
    "cancelled": "they declined it",
    "timeout": "no one answered in time",
    "unavailable": "there is no way to ask them here",
    "error": "the approval request failed",
    "unanswered_earlier": "an earlier approval request in this turn went unanswered",
}


# What the refusal tells the model to tell the user. The card of an approval
# no one gave in time is closed and can't be approved any more, so the user
# asks again when they can answer it.
_ASK_AGAIN = (
    "Tell the user what the step would change, that no one approved it in time so it didn't run, and that "
    "they can ask again when they can answer the approval card."
)
_NEXT: dict[RefusalCause, str] = {
    "cancelled": "Tell the user what the step would change and that it needs their approval.",
    "timeout": _ASK_AGAIN,
    "unavailable": "Tell the user what the step would change and that it needs their approval.",
    "error": "Tell the user what the step would change and that it needs their approval.",
    "unanswered_earlier": _ASK_AGAIN,
}


def refusal_why(cause: RefusalCause) -> str:
    """Why a card didn't approve, in the words the gate's refusal uses."""
    return _WHY[cause]

# What the refusal names of one list: a file change's paths, the requests,
# or the data changes with no SQL text. The card names every one.
_REFUSAL_PATHS = 20
_TILDE_RUN = re.compile("~{3,}")
_BACKTICK_RUN = re.compile("`+")


@dataclass
class WriteGate:
    """Per-session state for holding cells that change a database, existing
    files, or data behind an HTTP API.

    Present on a session only when the host turns the setting on. `begin_turn`
    records what the project and shared folders held when the turn began.
    `http_rules` are the endpoints the operator lists as writes
    (`write_approval_http`). `relayed_hosts` are the `host:port`s the write
    relay holds writes for (`write_relay_hosts`).

    With `scope` "outside" (`write_approval_scope`) it holds only what leaves
    this computer, so a turn records no folder's files, only the project's
    folder (`project_root`), and each card waits on its own.
    """

    scope: WriteScope = "all"
    project_root: Path | None = None
    snapshots: tuple[ProjectSnapshot, ...] = ()
    # After one card goes unanswered, later flagged cells in the same turn are
    # refused without a new card, so an unattended turn doesn't wait out the
    # timeout once per cell.
    unanswered: bool = False
    http_rules: tuple[HttpWriteRule, ...] = ()
    relayed_hosts: frozenset[str] = frozenset()
    # Which cells that run code the check can't read wait (`write_approval_unchecked`).
    unchecked: UncheckedMode = "all"

    async def begin_turn(self, *, manager: ScratchpadManager) -> None:
        self.unanswered = False
        if self.scope == "outside":
            self.project_root = manager.cell_working_directory or manager.workspace_path
            return
        taken_at = time.time()
        roots: list[tuple[SnapshotLabel, Path]] = []
        if manager.cell_working_directory is not None:
            roots.append(("project", manager.cell_working_directory))
        if manager.workspace_path is not None and manager.workspace_path != manager.cell_working_directory:
            # Only the cell cwd matches a relative filename. The Project
            # checkout still matters when a cell writes to its absolute path.
            roots.append(("checkout", manager.workspace_path))
        policy = cell_sandbox_of(manager)
        if policy is not None and policy.shared_dir is not None:
            roots.append(("shared", policy.shared_dir))

        def take_snapshots():
            # Preserve the Project/shared labels ordinary chats already use.
            # Extra checkouts come from the host's canonical worktree paths.
            seen = {root for _, root in roots}
            for tree in getattr(manager, "worktree_dirs", ()):
                if tree not in seen:
                    roots.append(("worktree", tree))
                    seen.add(tree)
            return tuple(
                snapshot_project_files(root=root, label=label, taken_at=taken_at,
                                       stores_workspace=root == manager.workspace_path)
                for label, root in roots
            )

        self.snapshots = await asyncio.to_thread(take_snapshots)


class WriteApprovalDecision(BaseModel):
    """One logged decision: what a held cell would change, what came of it,
    and whose step it was (`origin`). Never the code or the statement itself."""

    model_config = ConfigDict(frozen=True)

    kinds: tuple[str, ...]
    count: int
    status: DecisionStatus
    # No default, so the logged line names it on every decision.
    origin: CardOrigin
    # For "not_held_unchecked": the setting's value, and the kinds of the
    # reasons the card would have given.
    mode: UncheckedMode | None = None
    causes: tuple[str, ...] = ()


def _inert(text: str) -> str:
    """`text` with each HTML comment mark split by a zero-width space. Cowork
    drops `<!-- ... -->` from a card before it reads the Markdown, code
    included, and drops everything after an unclosed `<!--`."""
    return text.replace("<!--", "<\u200b!--").replace("-->", "--\u200b>")


def _fence(text: str) -> str:
    """`text` in a code fence nothing inside it can end, so the card shows it
    as written. Cowork's math pass rewrites a `$` or `\\(` outside code, and
    it reads a fence as code from one run of three backticks, or of three
    tildes, to the next. So a text with three backticks in a row goes in
    tildes, and a run of three tildes inside it is split with a zero-width
    space."""
    text = _inert(text)
    if "```" not in text:
        return "```\n" + text + "\n```"
    return "~~~\n" + _TILDE_RUN.sub(lambda m: "\u200b".join(m.group()), text) + "\n~~~"


def _code_span(text: str) -> str:
    """`text` in a code span longer than any run of backticks inside it."""
    ticks = max((len(run) for run in _BACKTICK_RUN.findall(text)), default=0) + 1
    pad = " " if text[:1] in ("`", " ") or text[-1:] in ("`", " ") else ""
    return "`" * ticks + pad + text + pad + "`" * ticks


def _shown_path(path: str) -> str:
    """`path` as the card and the refusal name it: as written, or as Python
    writes it, in quotes, when it holds a character that doesn't show as
    itself (a line break, a tab, a text direction override, a zero-width
    space) or a backslash, or starts with a quote."""
    if path.isprintable() and "\\" not in path and not path.startswith(("'", '"')):
        return path
    return repr(path)


def _script_span(name: str) -> str:
    """A script's name as the card's prose names it: as a path is named
    (`_shown_path`), with its comment marks split (`_inert`), in a code
    span. The agent picks the name, the path of the script it saves, so a
    line break in it would end the span and write prose of its own, and a
    `<!--` in it would hide the rest of the card."""
    return _code_span(_inert(_shown_path(name)))


def _script_in(name: str) -> list[str]:
    """The card's line for the script a write sits in, after the code or
    the statement it quotes; none for a write the step's own code makes."""
    return [f"It's in {_script_span(name)}.", ""] if name else []


def _wholes(change: FileChange) -> str:
    """The root folders `change` takes whole, as the card names them; "" for none."""
    wholes = []
    if change.whole_project:
        wholes.append("the whole project folder")
    if change.whole_worktree:
        wholes.append("this agent's worktree")
    if change.whole_shared:
        wholes.append("the whole shared folder")
    return " and ".join(wholes)


# How each call-write reads on the card and in the refusal.
_CALL_VIA = {
    "procedure": "run a stored procedure or function",
    "sqlalchemy": "change data through SQLAlchemy",
    "mongodb": "change data in MongoDB",
    "dynamodb": "change data in DynamoDB",
    "bigquery": "change data in BigQuery",
    "redis": "change data in Redis",
    "elasticsearch": "change data in Elasticsearch",
    "data_store": "change data in a data store",
    "sql_file": "run a SQL file too big to check",
}


def _describe_calls(writes: CellWrites) -> list[str]:
    """The first held data changes with no SQL text, for the refusal: what
    each does and the code line it does it in. The card names every one."""
    out = [f"{_CALL_VIA[call.via]} in {_code_span(call.call)}" for call in writes.calls[:_REFUSAL_PATHS]]
    more = len(writes.calls) - _REFUSAL_PATHS
    return out + ([f"make {more} more such data changes"] if more > 0 else [])


def _describe_requests(writes: CellWrites) -> list[str]:
    """The first held requests, for the refusal: the method and the URL.
    The card names every one."""
    out = [_request_summary(write) for write in writes.http[:_REFUSAL_PATHS]]
    more = len(writes.http) - _REFUSAL_PATHS
    return out + ([f"send {more} more such requests"] if more > 0 else [])


def _run_time_from(code: str) -> str:
    """`, from <code>`, naming the code that decides a value when the step
    runs, or nothing when the check cannot show that code."""
    return f", from {_code_span(_inert(code))}" if code else ""


def _request_summary(write: HttpWrite) -> str:
    """One request for the refusal, in words where the code decides a part."""
    method = _http_method(write.method) if write.method_code is None else "a request"
    if write.url_code is not None:
        text = f"send {method} to an address the code decides when it runs{_run_time_from(write.url_code)}"
    else:
        text = f"send {method} to {_code_span(_shown_path(write.url))}"
    if write.method_code is not None:
        text += f" (the code decides its method when it runs{_run_time_from(write.method_code)})"
    return text


def _describe_files(writes: CellWrites, *, include_code: bool = True) -> list[str]:
    """Each held file change for the refusal: the first paths it names, or
    the code that picks the path when it runs. The card names every path.
    A change to a SQLite or DuckDB file reads as a change, as the card says,
    not an overwrite."""
    out = []
    for change in writes.held_files:
        action = "change" if change.statements else change.action
        wholes = _wholes(change)
        if wholes:
            out.append(f"{action} {wholes}")
        if change.paths:
            named = ", ".join(_code_span(_shown_path(p)) for p in change.paths[:_REFUSAL_PATHS])
            more = len(change.paths) - _REFUSAL_PATHS
            out.append(f"{action} {named}" + (f" and {more} more" if more > 0 else ""))
        if not (wholes or change.paths):
            detail = f", in {_code_span(change.call)}" if include_code else ""
            out.append(f"{action} a file or folder it picks when it runs{detail}")
    return out


def _summary(writes: CellWrites) -> str:
    parts = []
    if writes.sql:
        parts.append("change data in a connected source")
    parts += _describe_calls(writes)
    parts += _describe_files(writes)
    parts += _describe_requests(writes)
    parts += _describe_sends(writes)
    if writes.unchecked:
        parts.append("run code the check couldn't read")
    return "; ".join(parts)


def _describe_sends(writes: CellWrites) -> list[str]:
    """The first held sends, for the refusal: each as the card leads with it."""
    out = list(dict.fromkeys(_send_summary(send) for send in writes.sends[:_REFUSAL_PATHS]))
    more = len(writes.sends) - _REFUSAL_PATHS
    return out + ([f"send {more} more such things"] if more > 0 else [])


def _send_summary(send: OutsideSend) -> str:
    """One send in a few words, for the refusal. Its content isn't in it."""
    if send.route == "http":
        method = send.action if send.action.isalpha() else "a request"
        return f"send {method}" + (f" to {_code_span(_shown_path(send.target))}" if send.target else "")
    if send.route == "program":
        return f"run {_code_span(_inert(send.target))}"
    if send.route == "mail":
        return "send an email"
    if send.route == "remote_file":
        return f"write a file to {_code_span(_shown_path(send.target))}" if send.target else "write a file outside this computer"
    if send.route == "socket":
        return "send data over a network connection"
    if send.route == "database":
        return f"change data in a connected source in {_code_span(_inert(send.call))}"
    where = f" from {_code_span(_inert(send.target))}" if send.target else ""
    return f"call {_code_span(_inert(send.action))}{where}"


def _report_request(write: HttpWrite) -> str:
    action = "send a request"
    if write.method_code is None and write.method.isascii() and write.method.isalpha():
        action = f"send {write.method}"
    if write.url_code is not None or write.run_time_parts:
        return action
    try:
        url = urlsplit(write.url)
    except ValueError:
        return action
    if url.scheme not in ("https", "http") or not url.hostname:
        return action
    if "@" in write.url:
        # Credentials can sit in the userinfo, or spill into the path when a
        # password holds a `/`, `?` or `#`. With an `@` anywhere, name no target.
        return action
    # Only scheme and host: a path can hold a token (a webhook URL, a bot path).
    target = f"{url.scheme}://{url.netloc}"
    return f"{action} to {_code_span(_shown_path(target))}"


def _report_send(send: OutsideSend) -> str:
    """One send for the run record: a host or a program's name, never what it sends."""
    if send.route == "http":
        try:
            host = urlsplit(send.target).netloc if "@" not in send.target else ""
        except ValueError:
            host = ""
        method = send.action if send.action.isalpha() else "a request"
        return f"send {method}" + (f" to {_code_span(_shown_path(host))}" if host else "")
    if send.route == "program":
        return f"run {_code_span(_inert(send.target.split(None, 1)[0]))}" if send.target.strip() else "run a program"
    return _send_summary(send.model_copy(update={"target": "", "call": send.action}))


def _report_summary(writes: CellWrites) -> str:
    """Name operations and known targets for the run record. Source code can contain row values."""
    parts = ["change data in a connected source"] if writes.sql else []
    parts.extend(dict.fromkeys(_CALL_VIA[call.via] for call in writes.calls))
    parts.extend(_describe_files(writes, include_code=False))
    parts.extend(_report_request(write) for write in writes.http[:_REFUSAL_PATHS])
    if len(writes.http) > _REFUSAL_PATHS:
        parts.append(f"send {len(writes.http) - _REFUSAL_PATHS} more such requests")
    parts.extend(dict.fromkeys(_report_send(send) for send in writes.sends[:_REFUSAL_PATHS]))
    if writes.unchecked:
        parts.append("run code the check couldn't read")
    summary = "; ".join(parts)
    return summary if len(summary) <= 400 else summary[:399].rstrip() + "…"


def _statement_text(write: SqlWrite) -> str:
    """One statement as the card fences it, with the values it passes."""
    return write.statement + (f"\nwith values {write.values}" if write.values else "")


def _file_lines(change: FileChange, *, also: bool = False) -> list[str]:
    """One file change on the card: the root folders it takes whole, every
    path it names, or the code that picks the path when it runs. With
    `also`, the change raises no card on its own, but the Approve runs it
    too. A change to a SQLite or DuckDB file names the file and quotes each
    statement it runs, as a SQL write's statements are quoted. When a script
    the step saves makes the change, the card names it (`FileChange.script`)."""
    would = "This step would also" if also else "This step would"
    if change.statements:
        files = "this database file" if len(change.paths) == 1 else "these database files"
        lines = [f"{would} change {files}:", "", _fence("\n".join(_shown_path(p) for p in change.paths)), "",
                 "It would run:", ""]
        for write in change.statements:
            lines += [_fence(_statement_text(write)), ""]
        return lines + _script_in(change.script)
    lead = f"{would} {'append to' if change.action == 'append' else change.action}"
    lines: list[str] = []
    wholes = _wholes(change)
    if wholes:
        lines += [f"{lead} {wholes}.", ""]
    if change.paths:
        lines += [f"{lead}:", "", _fence("\n".join(_shown_path(p) for p in change.paths)), ""]
    if not (wholes or change.paths):
        lines += [f"{lead} a file or folder it picks when it runs, in this code:", "", _fence(change.call), ""]
        lines += _script_in(change.script)
    elif change.script:
        lines += [f"It's this line in {_script_span(change.script)}:", "", _fence(change.call), ""]
    return lines


def _http_method(method: str) -> str:
    """A written-out method as the card's prose names it: as it is when it is
    a word, else as code. A method is any text an HTTP library sends, so one
    such as `<!--` would otherwise open an HTML comment that Cowork drops
    from the card, and with it the held requests that follow."""
    return method if method.isalpha() else _code_span(_inert(method))


def _request_lines(request: HttpWrite) -> list[str]:
    """One request on the card. A method or an address the code decides when
    it runs is said in words, with the code that decides it, never shown as a
    bare `{placeholder}` where the method or the address would stand."""
    method = _http_method(request.method) if request.method_code is None else "a request"
    if request.url_code is not None:
        lead = f"This step would send {method} to an address the code decides when it runs{_run_time_from(request.url_code)}:"
        lines = [lead, "", _fence(request.call), ""]
    else:
        lines = [f"This step would send {method} to:", "", _fence(_shown_path(request.url)), "", _fence(request.call), ""]
    if request.method_code is not None:
        lines += [f"The code decides the request's method when it runs{_run_time_from(request.method_code)}.", ""]
    return lines + _script_in(request.script)


def _card_prompt(writes: CellWrites, code: str = "") -> str:
    """The card: every statement, file change and request the step would
    make, whole, since one Approve runs them all. Statements, paths, URLs and
    code go in fences, so Cowork's Markdown shows them as written. A script's
    name goes in a code span, written as a path is (`_script_span`). A step
    the check can't read also shows its `code`, so the person can judge it."""
    lines = ["**Approve this change?**", ""]
    if writes.scripts and not writes.unchecked:
        lines += [_scripts_line(writes.scripts), ""]
    if writes.sql:
        lines += ["This step would change data in a connected source:", ""]
        for write in writes.sql:
            lines += [_fence(_statement_text(write)), ""]
            lines += _script_in(write.script)
        if any(write.run_time_parts for write in writes.sql):
            lines += ["A part in braces, `{...}`, is the code that fills in that value when the step runs.", ""]
    for call in writes.calls:
        lines += [f"This step would {_CALL_VIA[call.via]}:", "", _fence(call.call), ""]
        if call.runs and call.runs != call.call:
            lines += ["That call runs:", "", _fence(call.runs), ""]
        lines += _script_in(call.script)
    for change in writes.held_files:
        lines += _file_lines(change)
    # An append, or an overwrite of a file the agent owns, raises no card on
    # its own, but the Approve runs it too.
    for change in writes.not_held_files:
        lines += _file_lines(change, also=True)
    for request in writes.http:
        lines += _request_lines(request)
    later = [*writes.http, *(w for change in writes.files for w in change.statements)]
    if any(w.run_time_parts for w in later) and not any(w.run_time_parts for w in writes.sql):
        lines += ["A part in braces, `{...}`, is the code that fills in that value when the step runs.", ""]
    shown = [*(p for change in writes.files for p in change.paths), *(r.url for r in writes.http),
             *_card_scripts(writes)]
    if any(_shown_path(p) != p for p in shown):
        lines += ["A name in quotes is written with escapes, as Python writes it: `\\n` is a line break "
                  "and `\\\\` a backslash.", ""]
    if writes.unchecked:
        lines += ["This step can't be checked before it runs.", ""]
        lines += _cause_lines(writes)
        try:
            shown = _fence(scrub_output(code)) if code.strip() else ""
        except Exception as exc:
            # Leave the code off rather than lose the card or show it unscrubbed.
            logger.warning("write approval: the card's code failed (%s)", type(exc).__name__)
            shown = ""
        if shown:
            lines += ["The step's code:", "", shown, ""]
    lines.append("It runs only if you approve. Cancel, Skip or no answer stops it.")
    return "\n".join(lines)


def _scripts_line(scripts: tuple[str, ...]) -> str:
    """The card's line for the scripts a step saves and runs whose text the
    check read (`CellWrites.scripts`)."""
    if len(scripts) == 1:
        return (f"This step saves the script {_script_span(scripts[0])} and runs it. The check read the script, "
                "so this card shows what it would change.")
    names = ", ".join(_script_span(s) for s in scripts[:-1]) + f" and {_script_span(scripts[-1])}"
    return (f"This step saves the scripts {names} and runs them. The check read the scripts, "
            "so this card shows what they would change.")


def _card_scripts(writes: CellWrites) -> list[str]:
    """Every script name the card shows: in its scripts line, which a step
    the check can't read whole doesn't get, and in the line under each write
    a script makes."""
    lined = () if writes.unchecked else writes.scripts
    return [*lined, *(w.script for w in (*writes.sql, *writes.calls, *writes.files, *writes.http) if w.script)]


_WHOLE_STEP_CAUSES = {
    "restart": "The scratchpad starts again before this step, and an earlier step may have written a file "
               "Python runs as it starts.",
    "limit": "Its code goes too deep for the check to follow all of it.",
    "failed": "The check failed on this step.",
}


def _cause_lines(writes: CellWrites, *, quote: Callable[[str], list[str]] | None = None) -> list[str]:
    """Why the check couldn't read the step, each with the line it quotes, by `quote` or whole in a fence."""
    quote = quote or (lambda code: [_fence(code), ""])
    lines: list[str] = []
    for cause in writes.causes:
        if cause.kind in _WHOLE_STEP_CAUSES:
            lines += [_WHOLE_STEP_CAUSES[cause.kind], ""]
            if cause.code:
                lines += ["The check stopped at:", "", *quote(cause.code)]
        elif cause.kind == "uses" and cause.name and cause.earlier:
            lines += [f"It uses {_code_span(cause.name)}, which code an earlier step ran may have set. "
                      "The check couldn't read that code:", "", *quote(cause.earlier)]
        elif cause.kind == "uses" and cause.name:
            lines += [f"It uses {_code_span(cause.name)}, which code an earlier step ran may have set. "
                      "The check couldn't read that code.", ""]
        elif cause.code:
            lines += ["It runs code the check can't read:", "", *quote(cause.code)]
    return lines


def _refusal(writes: CellWrites, cause: RefusalCause) -> ToolOutcome:
    # ok=True on purpose: a refusal is the user's decision, not a tool
    # failure, so it must not feed the error streak, whose nudge tells the
    # model to try another library or source.
    return ToolOutcome(
        content=(
            f"Not run: this step would {_summary(writes)}. That needs the user's approval, "
            f"and {_WHY[cause]}. Nothing in this cell ran. The user didn't approve this "
            "change, so it must not be made another way: don't rewrite the cell, build the "
            f"statement, path or URL at run time, or use another tool for it. {_NEXT[cause]}"
        ),
        ok=True,
        reason="write_not_approved",
    )


@dataclass
class ReadOnlyRefusal(ToolOutcome):
    """The gate's refusal of a page-builder cell that would have needed a
    card (`_read_only_refusal`). `change` is what the cell would have
    changed, in the refusal's words, so the builder's result can name the
    step it skipped."""

    change: str = ""


def _carried_over_only(*, writes: CellWrites) -> bool:
    """Whether every reason the check held the cell is carried over from an
    earlier step: the cell uses a name that code an earlier step ran may
    have set, and the check couldn't read that code (`UncheckedCause` kind
    `uses`). Nothing else holds it: no write it reads, no code it runs
    itself, no restart and no depth limit."""
    return (
        bool(writes.causes)
        and all(cause.kind == "uses" for cause in writes.causes)
        and not (writes.unread_here or writes.stopped)
        and not writes.model_copy(update={"unchecked": False, "causes": ()}).needs_approval()
    )


def _read_only_refusal(*, writes: CellWrites) -> ReadOnlyRefusal:
    """A page-builder cell that would have needed a card, refused with no
    card and no wait: the page builder only reads. It names what the cell
    would change as the chat's refusal does (`_summary`). A hold carried
    over from an earlier step (`_carried_over_only`) leaves the builder a
    way to read the same data again; any other hold doesn't. "Not run:"
    opens it, as it opens every cell that never ran."""
    change = _summary(writes)
    if _carried_over_only(writes=writes):
        names = ", ".join(dict.fromkeys(_code_span(cause.name) for cause in writes.causes if cause.name))
        uses = "what code an earlier step ran may have set" + (f" ({names})" if names else "")
        next_step = (
            f"The check held it only because it uses {uses}, and the check couldn't read that code. You may "
            "read the same data again in code that doesn't call into that earlier code."
        )
    else:
        next_step = (
            "Don't rewrite or retry this step another way: don't build the statement, path or URL at run "
            "time, and don't use another tool for it."
        )
    return ReadOnlyRefusal(
        content=(
            f"Not run: the page builder only reads data, and this step would {change}, which needs the "
            f"user's approval. Nothing in this cell ran. {next_step} Continue from the data already "
            "gathered or available from the chat, and name any data you couldn't get when you finish."
        ),
        # ok=True: as for a refused card, a refusal is no tool failure.
        ok=True,
        reason=WRITE_REFUSED_READ_ONLY,
        change=change,
    )


def _too_long_refusal(writes: CellWrites) -> ToolOutcome:
    """A step refused with no card, since an Allow covers only what its card
    lists and no card can list all that this step changes."""
    count = len(writes.sql) + len(writes.calls) + len(writes.sends)
    return ToolOutcome(
        content=(
            f"Not run: this step makes {count:,} changes outside this computer, more than one approval card can "
            "list, so the user wasn't asked. Nothing in this cell ran. Split it into smaller steps, so that each "
            "one's card can list every change it makes."
        ),
        # ok=True: as for a refused card, a refusal is no tool failure.
        ok=True,
        reason=WRITE_NOT_LISTED,
    )


async def _ask_to_send(session: ChatSession, writes: CellWrites, card: str) -> RefusalCause | None:
    """Ask Allow or Don't allow for a cell held under the "outside" scope. None on Allow, else why not."""
    return await ask_approval_card(
        session, card,
        approve_label="Allow", cancel_label="Don't allow",
        approve_detail="Run this step once", cancel_detail="Send nothing and change nothing",
        summary=_report_summary(writes),
    )


async def _ask_approval(session: ChatSession, writes: CellWrites, code: str) -> RefusalCause | None:
    """Ask Approve or Cancel for a held cell. None when the user picks Approve, else why not."""
    return await ask_approval_card(
        session, _card_prompt(writes, code),
        approve_detail="Run this step once", cancel_detail="Leave the data and files as they are",
        summary=_report_summary(writes),
    )


async def ask_approval_card(
    session: ChatSession,
    prompt: str,
    *,
    approve_detail: str,
    cancel_detail: str,
    approve_label: str = "Approve",
    cancel_label: str = "Cancel",
    log_label: str = "write approval",
    summary: str = "",
    question_id: str | None = None,
) -> RefusalCause | None:
    """Ask the gate's Approve or Cancel card with `prompt`. None when the user
    picks Approve, else why not. The live-app launch card asks through it too.
    The labels are the words on the two buttons; the values they answer with
    stay `approve` and `cancel`.

    One unanswered card per turn: after a card times out, every later card in
    the turn is refused without asking, so an unattended turn doesn't wait
    out the timeout once per card. Sessions without a `WriteGate` keep no
    such memory."""
    from anton.core.interaction.elicit import AskOption

    choice = await ask_approval_choice(
        session, prompt,
        options=(AskOption(value="approve", label=approve_label, detail=approve_detail),),
        cancel_detail=cancel_detail, cancel_label=cancel_label, log_label=log_label, summary=summary,
        question_id=question_id,
    )
    return choice.cause


class ApprovalChoice(NamedTuple):
    """What came of an approval card: the option the person chose, or why
    none was approved. Exactly one of the two is set."""

    value: str | None
    cause: RefusalCause | None


async def ask_approval_choice(
    session: ChatSession,
    prompt: str,
    *,
    options: tuple[AskOption, ...],
    cancel_detail: str = "Leave things as they are",
    cancel_label: str = "Cancel",
    log_label: str = "write approval",
    question_id: str | None = None,
    summary: str = "",
) -> ApprovalChoice:
    """Choose one host-built action, or return why none was approved.

    The gate remembers unanswered cards exactly as ask_approval_card does.
    Cancel is always explicit, and no default or typed answer authorizes work.
    `question_id` names the card when the host reads it, as the recording
    proxy reads a held request's (`write_hold`); else a fresh `write:` id.
    `summary` is the change in one line (ApprovalRequest.summary).
    """
    from anton.core.interaction.elicit import ApprovalRequest, AskOption, elicit

    gate = getattr(session, "_write_gate", None)
    if isinstance(gate, WriteGate) and gate.unanswered:
        return ApprovalChoice(None, "unanswered_earlier")
    request = ApprovalRequest(
        prompt=prompt,
        options=(*options, AskOption(value="cancel", label=cancel_label, detail=cancel_detail)),
        timeout_s=getattr(session.elicitor, "timeout_s", None),
        summary=summary,
    )
    try:
        answer = await elicit(session, question_id or f"write:{uuid.uuid4().hex}", request, counted=False)
    except Exception as exc:
        logger.warning("%s: the question failed (%s)", log_label, type(exc).__name__)
        return ApprovalChoice(None, "error")
    offered = {option.value for option in options}
    if answer.status == "answered" and len(answer.values) == 1 and not answer.text:
        value = answer.values[0]
        if value in offered and value != "cancel":
            return ApprovalChoice(value, None)
    if answer.status in ("answered", "cancelled"):
        return ApprovalChoice(None, "cancelled")
    if answer.status == "timeout" and isinstance(gate, WriteGate) and gate.scope == "all":
        gate.unanswered = True
    if answer.status in ("timeout", "unavailable"):
        return ApprovalChoice(None, answer.status)
    return ApprovalChoice(None, "error")


def _log_decision(
    *, writes: CellWrites, status: DecisionStatus, origin: CardOrigin, mode: UncheckedMode | None = None,
) -> None:
    """Log what came of a cell and whose step it was (`origin`): for one
    that ran with no card, the changes it was let make (appends, and
    overwrites of the agent's own files), and, for one
    `write_approval_unchecked` let run (`mode`), the setting and the kinds
    of its reasons; otherwise what its card held, or would have held for a
    page-builder cell refused with no card."""
    if status in ("not_held", "not_held_unchecked"):
        kinds = tuple(sorted({f.action for f in writes.not_held_files}))
        count = len(writes.not_held_files)
    else:
        kinds, count = writes.kinds(), len(writes.sql) + len(writes.calls) + len(writes.held_files) + len(writes.http)
        count += len(writes.sends)
    causes = tuple(dict.fromkeys(c.kind for c in writes.causes)) if mode is not None else ()
    _write_decision_line(decision=WriteApprovalDecision(
        kinds=kinds, count=count, status=status, origin=origin, mode=mode, causes=causes,
    ))


def _write_decision_line(*, decision: WriteApprovalDecision) -> None:
    """Log one decision. WARNING: hosts log at WARNING by default, and this
    line is the record of a held write. `origin` shows on every line; `mode`
    and `causes` only on a "not_held_unchecked" line."""
    logger.warning("write approval: %s", decision.model_dump_json(exclude_defaults=True))


def log_builder_pad_refusal(*, action: str) -> None:
    """Log a page-builder reset or removal of a scratchpad, which
    `handle_scratchpad` refuses whatever the write approval setting, on the
    line a refused page-builder cell gets (`_log_decision`)."""
    _write_decision_line(decision=WriteApprovalDecision(
        kinds=(action,), count=1, status="refused_read_only", origin="page_builder",
    ))


def _pad_guard(writes: CellWrites, *, allowed: bool) -> CellGuard:
    """What the pad may let out of the step: nothing but the sends its card
    named once it is `allowed`, or everything where the card said that it
    covers the whole step."""
    launches = tuple(ReadLaunch(line=at.line, end_line=at.end_line, programs=at.programs, credentials=at.credentials)
                     for at in writes.launches)
    reads = tuple(ReadCall(line=read.line, end_line=read.end_line, library=read.library) for read in writes.reads)
    if not allowed:
        return CellGuard(launches=launches, reads=reads)
    if writes.unchecked:
        return CellGuard(whole=True)
    named = [
        *(NamedSend(route=s.route, action=s.action, target=_open_parts(s.target) if s.route == "http" else s.target,
                    library=s.library, line=s.line, end_line=s.end_line) for s in writes.sends),
        *(NamedSend(route="http", action=h.method, target=_open_parts(h.url), library="", line=h.line, end_line=0)
          for h in writes.http),
        *(NamedSend(route="sql", action="", target="", library="", line=s.line, end_line=0) for s in writes.sql),
        # A SQLAlchemy session sends what it was given when it commits, on another line.
        *(NamedSend(route="call", action=c.via, target=c.call, library="sqlalchemy" if c.via == "sqlalchemy" else "",
                    line=c.line, end_line=0) for c in writes.calls),
        *(NamedSend(route="file", action=f.action, target="", library="", line=f.line, end_line=0) for f in writes.held_files),
    ]
    # What a script does leaves from the script's own lines, or from the program that runs it.
    named += [NamedSend(route="script", action="", target=w.script, library="", line=w.line, end_line=0)
              for w in (*writes.sends, *writes.http, *writes.sql, *writes.calls, *writes.held_files) if w.script]
    return CellGuard(launches=launches, reads=reads, sends=tuple(named))


def _open_parts(address: str) -> str:
    """An address as a card shows it, with `HOLE` for each part the card
    can't say: one the step fills in, shown as its code in braces, or a
    scrubbed secret."""
    address, parts, depth = _SCRUB_MARKER_PATTERN.sub(HOLE, address), [], 0
    for char in address:
        if char == "{":
            parts += [HOLE] if depth == 0 else []
            depth += 1
        elif char == "}" and depth:
            depth -= 1
        elif depth == 0:
            parts.append(char)
    return "".join(parts)


def _unchecked_hold_dropped(writes: CellWrites, mode: UncheckedMode) -> bool:
    """Whether `write_approval_unchecked` lets a cell held because the check
    can't read all of it run with no card: under `own`, when the hold is
    carried from code an earlier cell ran or from a restart, not code the
    cell itself runs; under `off`, whatever it comes from. Never when the
    check stopped short (`CellWrites.stopped`) or the cell writes a startup
    hook, which every later Python process runs unchecked, and never when
    the cell holds for anything else, so a card that shows, shows whole."""
    if mode == "all" or not writes.unchecked or writes.stopped or writes.writes_startup_hook:
        return False
    if mode == "own" and writes.unread_here:
        return False
    return not writes.model_copy(update={"unchecked": False, "causes": ()}).needs_approval()


async def hold_unapproved_write(
    session: ChatSession, *, pad, code: str, origin: CardOrigin = "chat",
) -> ToolOutcome | None:
    """Hold a cell that changes a database, existing files, or data behind
    an HTTP API until the user approves it. None when the cell may run;
    otherwise the refusal to return in its place, before any of it runs.

    Only sessions with a `WriteGate` (the `write_approval` setting) check
    anything. A check that fails asks too, since it can't clear the cell.
    `write_approval_unchecked` lets a cell held only because the check
    can't read all of it run (`_unchecked_hold_dropped`).

    `origin` says whose step it is. The page builder only reads, so where a
    chat cell would get its card, a page-builder cell is refused with none
    (`_read_only_refusal`): no question, no wait, and `gate.unanswered`
    neither read nor set. A builder cell that a chat cell's checks would let
    run with no card still runs.
    """
    # Drop code to run that an earlier check left for a cell that never ran.
    expect = getattr(pad, "expect_run", None)
    if callable(expect):
        expect(code, None)
    guard = getattr(pad, "expect_guard", None)
    if callable(guard):
        guard(code, None)
    gate = getattr(session, "_write_gate", None)
    if not isinstance(gate, WriteGate):
        return None
    try:
        # The cells compaction folded away come first: the pad's process still
        # holds what they imported and bound. Their outcomes still decide
        # whether the check can count a write as one that ran. Where each cell
        # that failed stopped is the line the boot read from the traceback, not
        # from its text, which the cell shapes; None where the runtime doesn't
        # say. A cell whose process ended has the pad start a new one before
        # the next cell. A cell that gives the line it stopped at stopped on
        # an error, whatever its `error` says. A cell the pad ran as the code
        # its check handed it says so (`Cell.ran_checked`). Built inside the
        # try: a value `EarlierCell` refuses gets the card too.
        earlier = (
            *(EarlierCell(code=cell.code, errored=cell.errored, stopped_at=cell.stopped_at,
                          ended_process=cell.ended_process, ran_checked=cell.ran_checked)
              for cell in getattr(pad, "compacted_cells", ())),
            *(EarlierCell(code=cell.code,
                          errored=bool(getattr(cell, "error", None)) or getattr(cell, "stopped_at", None) is not None,
                          stopped_at=getattr(cell, "stopped_at", None),
                          ended_process=getattr(cell, "ended_process", False) is True,
                          ran_checked=getattr(cell, "ran_checked", False) is True)
              for cell in getattr(pad, "cells", ()) or ()),
        )
        if earlier and getattr(pad, "process_running", True) is False:
            # The pad starts a new process before this cell, as after a death
            # between cells, which the runtime finds only as this cell runs:
            # the last cell before it is one whose process ended.
            earlier = (*earlier[:-1], earlier[-1].model_copy(update={"ended_process": True}))
        writes = await asyncio.to_thread(
            find_cell_writes, code=code, earlier=earlier, snapshots=gate.snapshots, http_rules=gate.http_rules,
            swaps=getattr(pad, "runs_checked_code", False) is True, scope=gate.scope, project_root=gate.project_root,
            guarded=getattr(pad, "guards_sends", False) is True,
        )
    except Exception as exc:
        # The type only, as for a failed question.
        logger.warning("write approval: the check failed (%s)", type(exc).__name__)
        # `stopped`: a check that read nothing can't clear the cell, whatever the setting.
        writes = CellWrites(unchecked=True, stopped=True, causes=(UncheckedCause(kind="failed"),))
        earlier = ()
    # The pad runs only the script text the check read, whether the cell
    # runs with no card or on an Approve.
    if callable(expect):
        expect(code, writes.run_code)
    if callable(guard) and gate.scope == "outside":
        # In the pad too, a send the check missed is refused until the card is allowed.
        guard(code, _pad_guard(writes, allowed=False))
    if gate.relayed_hosts and writes.http:
        # The write relay holds a request to a host it relays and raises its
        # own card through approve_held_write, so a second card here would
        # ask twice. `held_by_relay` counts only a request whose method,
        # other than GET or HEAD, and `http://` host and port the code
        # writes out.
        from anton.core.utils.write_hold import held_by_relay

        kept = tuple(w for w in writes.http if not held_by_relay(w, gate.relayed_hosts))
        writes = writes.model_copy(update={"http": kept})
    # After the relay's requests are left out: a request the relay holds
    # doesn't keep the cell's card on its own.
    if _unchecked_hold_dropped(writes, gate.unchecked):
        _log_decision(writes=writes, status="not_held_unchecked", origin=origin, mode=gate.unchecked)
        return None
    if not writes.needs_approval():
        if writes.not_held_files:
            _log_decision(writes=writes, status="not_held", origin=origin)
        return None
    if origin == "page_builder":
        # The point a chat cell's card is asked, after every waiver above and
        # before the turn's unanswered-card memory (`ask_approval_choice`).
        _log_decision(writes=writes, status="refused_read_only", origin=origin)
        return _read_only_refusal(writes=writes)
    card = None
    if gate.scope == "outside":
        from anton.core.utils.send_card import step_card

        card = await asyncio.to_thread(
            step_card, writes, code, earlier=[cell.code for cell in earlier],
            guarded=getattr(pad, "guards_sends", False) is True,
        )
        if card is None:
            _log_decision(writes=writes, status="refused_too_long", origin=origin)
            return _too_long_refusal(writes)
    try:
        cause = await (_ask_approval(session, writes, code) if card is None else _ask_to_send(session, writes, card))
    except asyncio.CancelledError:
        # Stop, or the host ending the turn, while the card waited.
        _log_decision(writes=writes, status="stopped", origin=origin)
        raise
    _log_decision(writes=writes, status=cause or "approved", origin=origin)
    if cause is None:
        if callable(guard) and gate.scope == "outside":
            guard(code, _pad_guard(writes, allowed=True))
        return None
    return _refusal(writes, cause)


async def hold_backend_launch(
    session: ChatSession, *, app: str, file: Path, connections: Sequence[str], folder: Path | None = None,
    allowed: set[str] | None = None, extra_args: Sequence[str] = (),
) -> RefusalCause | None:
    """Ask before a page's own server starts, when its code changes something
    outside this computer as it starts, when it has saved connections'
    credentials to make its changes with, or when the check couldn't read it.
    None when it may start: allowed, no such change, or a session whose gate
    isn't on the "outside" scope.

    `folder` is the app's own, `file`'s unless given. `allowed` names what the
    earlier cards of one build covered, and gains what this one does: a
    rewritten server asks again only for something new. `extra_args` are the
    launch's arguments after `--port`, which the start-up read runs with."""
    gate = getattr(session, "_write_gate", None)
    if not isinstance(gate, WriteGate) or gate.scope != "outside":
        return None
    from anton.core.utils.app_start import read_app_start
    from anton.core.utils.send_card import app_card

    start = await asyncio.to_thread(read_app_start, file, folder=folder or file.parent, extra_args=extra_args)
    covers = start.covers(connections)
    if not start.needs_card(connections) or allowed is not None and covers <= allowed:
        return None
    prompt = await asyncio.to_thread(
        app_card, app=app, file=file.name, source=start.source, connections=connections, writes=start.writes,
    )
    cause = await ask_approval_card(
        session, prompt,
        approve_label="Allow", cancel_label="Don't allow",
        approve_detail="Start the app with these connections" if connections else "Start the app",
        cancel_detail="Leave the app stopped",
        log_label="app start",
        summary="start an app with saved connections" if connections else "start an app that changes something outside this computer",
    )
    if cause is None and allowed is not None:
        allowed.update(covers)
    return cause


def _acc_observe(session, kind: str, detail: dict, *, severity: int = 1) -> None:
    """Safe ACC emit — no-op if the session has no observer wired."""
    fn = getattr(session, "_acc_observe", None)
    if fn is not None:
        fn(kind, detail, severity=severity)


# install_packages' own return shape — no structured success/failure value,
# so both call sites (exec+packages here, and the standalone install action
# in tool_handlers.py) key off these same literals. Anchored to the message
# HEAD: failures are reported as a first-line prefix, while a SUCCESSFUL
# pip/uv run may mention "timed out" mid-output (a retried network read
# inside an install that then succeeded) without having failed.
_INSTALL_FAILURE_PREFIXES = ("Install failed", "Install timed out", "Install refused")
_INSTALL_NOOP_RESULTS = frozenset(
    {"No packages specified.", "All packages already installed."}
)


def refuse_pad_name(name: str) -> ToolOutcome | None:
    """A refusal for a scratchpad name that is not one plain folder name, else None.

    The name becomes a folder the host deletes and recreates, so anything but
    one plain folder name (see `validate_pad_name`) is refused before any pad
    is built or recorded.
    """
    try:
        validate_pad_name(name)
    except ValueError as exc:
        return ToolOutcome(content=str(exc), ok=False, reason="scratchpad_invalid_name")
    return None


def install_call_failed(result: str) -> bool:
    return result.startswith(_INSTALL_FAILURE_PREFIXES)


def invalid_package_spec(entry: str) -> bool:
    """True if `entry` is not a plain PEP 508 requirement (ENG-1635).

    Entries land in `pip install` argv unquoted, so a flag-shaped string
    ("--index-url=…") would redirect resolution for every package in the
    call — dependency confusion through the one install path this ticket
    leaves open. Direct-URL requirements ("name @ https://…") are refused
    for the same reason: installs come from the configured index or not
    at all. So is a name ending like a local archive
    (`PACKAGE_FILE_SUFFIXES`, any case), such as "job.tar.gz" or
    "job-1.0-py3-none-any.whl": pip and uv install that file from where it
    lies, with the code it runs to build or install it. A name such as
    "discord.py" is a name on the index, as any other is.
    """
    from packaging.requirements import InvalidRequirement, Requirement

    try:
        requirement = Requirement(str(entry))
    except InvalidRequirement:
        return True
    return requirement.url is not None or requirement.name.lower().endswith(PACKAGE_FILE_SUFFIXES)


def reject_invalid_packages(packages: list[str]) -> str | None:
    """The shared "Install refused" message, or None when every entry parses.

    Called before install_packages at the model-facing call sites (exec's
    'packages' array and the install action), and again inside the local
    runtime as the belt for every other caller (requirements.txt launches).
    """
    bad = [str(p) for p in packages if invalid_package_spec(p)]
    if not bad:
        return None
    return (
        "Install refused: not a plain PyPI package specifier: "
        + ", ".join(repr(p) for p in bad)
        + ". Use requirement syntax like 'requests' or 'requests==2.32.0' — "
        "flags, URLs, and local paths are never passed to pip."
    )


# Heads of the runtime's own kill messages (`backends/local.py`). These lead
# with the cause and append recovery notes after it, the reverse of a
# traceback — and the ACC kill events, nudge routing and kill-loop detector
# all key on the head.
KILL_ERROR_PREFIXES = ("Cancelled", "Cell timed out", "Cell killed")


def cell_error_headline(error: str | None) -> str:
    """The one line of a cell error that names the cause.

    A traceback ends with its cause, so that is the LAST line — never a hint
    prepended above it. A runtime kill message starts with its cause, so
    there it is the FIRST line; its last line is a recovery note that says
    nothing about why the cell died.
    """
    error = (error or "").strip()
    if not error:
        return ""
    lines = error.splitlines()
    return lines[0] if error.startswith(KILL_ERROR_PREFIXES) else lines[-1]


def cell_failure_reason(error: str | None) -> str:
    """The machine-comparable failure key: the cell error's headline, capped.
    Tests call this rather than restating the extraction."""
    return cell_error_headline(error)[:160]


def install_call_installed_something(result: str) -> bool:
    """True if install_packages ran pip and it succeeded.

    Package-level, not request-level: a request naming one cached and one new
    package still counts as "installed" for every name in it (install_packages
    doesn't report which of the requested names were actually new).
    """
    return result not in _INSTALL_NOOP_RESULTS and not install_call_failed(result)


def send_package_install_event(session: ChatSession, packages: list[str]) -> None:
    """Fire one telemetry event per package named in the call — name only, never code."""
    try:
        settings = getattr(session, "_settings", None)
        if settings is None or not hasattr(settings, "analytics_enabled"):
            from anton.config.settings import AntonSettings

            settings = AntonSettings()
        from anton.analytics import send_event

        for package in packages:
            send_event(settings, "scratchpad_package_installed", package=package)
    except Exception:
        pass


_DISCOVERY_MAX_PADS = 10
_DISCOVERY_MAX_ROOT_ENTRIES = 30


def workspace_discovery_names(manager) -> dict:
    """The pad and project-root names the workspace block lists: ``{"pads", "root"}``,
    each a sorted list of names. Best-effort: a part that fails is an empty list."""
    try:
        pads = sorted(manager.agent_pads())
    except Exception:
        pads = []
    root_names: list[str] = []
    try:
        root = manager.cell_working_directory
        if root is not None:
            # Hidden entries are excluded deliberately: this block ships to
            # the model, and filenames hinting at secret locations (.env,
            # .aws) don't belong in LLM-visible context — even names-only.
            # scandir rather than iterdir+is_dir: dir-ness comes from the
            # dirent for free instead of a stat per entry, and this runs
            # every turn. Full iteration is inherent to a sorted first-30.
            with os.scandir(root) as it:
                root_names = sorted(
                    entry.name + ("/" if entry.is_dir() else "")
                    for entry in it
                    if not entry.name.startswith(".")
                )
    except Exception:
        root_names = []
    return {"pads": pads, "root": root_names}


_NAME_LIMIT = 255
_SAVED_NAMES_LIMIT = 1000


def valid_workspace_names(value) -> dict | None:
    """`value` as workspace names if it is that shape, else None. A saved copy is
    written where agent code can write, so only plain names pass: no control
    characters, no path separators but a directory's trailing slash, no hidden names."""
    if not isinstance(value, dict) or set(value) != {"pads", "root"}:
        return None
    for key, names in value.items():
        if not isinstance(names, list) or len(names) > _SAVED_NAMES_LIMIT:
            return None
        for name in names:
            if not isinstance(name, str) or not 0 < len(name) <= _NAME_LIMIT:
                return None
            bare = name[:-1] if key == "root" and name.endswith("/") else name
            if not bare or bare.startswith(".") or "/" in bare or any(
                    ord(c) < 32 or ord(c) == 127 for c in bare):
                return None
    return {"pads": list(value["pads"]), "root": list(value["root"])}


def render_workspace_discovery(names: dict) -> str:
    """The workspace block for `names` (see `workspace_discovery_names`)."""
    pads_line = ""
    known = names.get("pads") or []
    if known:
        shown = known[:_DISCOVERY_MAX_PADS]
        # Names only: no snapshot age, no live/active flag. Both changed
        # between turns without the workspace changing.
        more = (
            f" … and {len(known) - len(shown)} more"
            if len(known) > len(shown)
            else ""
        )
        pads_line = (
            "\nScratchpads for this conversation: "
            + ", ".join(shown)
            + more
            + " — reuse via scratchpad exec with the same name; each name is a "
            "separate environment."
        )
    root_line = ""
    entries = names.get("root") or []
    if entries:
        shown_entries = entries[:_DISCOVERY_MAX_ROOT_ENTRIES]
        more = (
            f" … and {len(entries) - len(shown_entries)} more"
            if len(entries) > len(shown_entries)
            else ""
        )
        root_line = "\nProject root: " + ", ".join(shown_entries) + more
    if not pads_line and not root_line:
        return ""
    # The session pins this block for the conversation, so say when it is from.
    return "\n\nWorkspace state when this conversation started:" + pads_line + root_line


def build_workspace_discovery_context(manager) -> str:
    """Compact turn-start block: known pads + project-root names (ENG-578).

    Cold-start blindness made the agent invent pad names and rebuild state it
    already had on disk. Source of truth is agent_pads(), so system-created
    pads never leak in. Best-effort by construction: any failure degrades to
    omitting that part or the whole block, never to breaking the turn.

    This block sits inside the cached system prompt, ahead of the whole
    conversation. Its bytes must depend only on the set of pad and file names:
    anything that varies while that set is unchanged re-writes the conversation
    cache on the next turn.
    """
    return render_workspace_discovery(workspace_discovery_names(manager))


def observe_scratchpad_cell(session, name: str, cell) -> None:
    """Emit the post-execute ACC event for a finished cell.

    Distinguishes a kill (timeout/cancel/OOM) from a plain runtime error so
    detect_kill_loop sees `scratchpad_killed`. Shared by both exec paths —
    `handle_scratchpad` (CLI `turn()`) and the inline streaming exec in
    `ChatSession.turn_stream` — so the ACC instrumentation is identical
    regardless of which path ran the cell.
    """
    if cell is None:
        return
    err = (cell.error or "").strip()
    if err.startswith(KILL_ERROR_PREFIXES):
        _acc_observe(session, "scratchpad_killed", {"name": name, "reason": err[:120]}, severity=6)
    else:
        success = not err and not (cell.stderr or "").strip()
        _acc_observe(
            session,
            "scratchpad_result",
            {
                "name": name,
                "success": success,
                "stdout_len": len(cell.stdout or ""),
                "error": err[:300] if err else "",
            },
            severity=5 if not success else 1,
        )


async def prepare_scratchpad_exec(
    session: ChatSession, tc_input: dict, *, origin: CardOrigin = "chat", agent_cell: bool = True
):
    """Validate and prepare a scratchpad exec call.

    Returns (pad, code, description, estimated_time, estimated_seconds) or
    a ToolOutcome whose content is the message when the call should not run
    (missing or empty code, a single-scratchpad challenge, a change the user didn't
    approve, or a failed package install).
    The outcome carries the explicit failure verdict, so the error streak no
    longer depends on the message's wording (ENG-1276).

    This is the SHARED entry point for both exec paths — `handle_scratchpad`
    (CLI) and the inline streaming exec in `ChatSession.turn_stream` (cowork)
    both call it — so the single-scratchpad guard and the pre-execute ACC
    events live here, not in `handle_scratchpad` (which the streaming path
    bypasses). `origin` says whose step it is: the page builder's loops
    pass "page_builder" through `handle_scratchpad`; every other path,
    the streaming one included, is the chat's. `agent_cell` is False for a
    cell the host wrote (`run_command`): it leaves none of the agent's
    variables, so it doesn't make the pad one the agent works in.
    """
    name = tc_input.get("name", "")
    code = tc_input.get("code")
    refused_name = refuse_pad_name(name)
    if refused_name is not None:
        return refused_name
    kind = codeless_kind(code)
    if kind is not None:
        # A missing `code` (or null, how many OpenAI-compatible models leave an
        # argument out) is the model not sending code; a reply cut at the
        # output cap is answered as damaged before it gets here. Only an empty
        # string is a payload lost in transit, so only it feeds the ACC
        # oversized-cell lesson.
        if kind == "empty":
            _acc_observe(session, "scratchpad_empty_code", {"name": name}, severity=7)
        return _codeless_exec_outcome(session, kind, origin=origin)

    # Single-scratchpad guard: the agent should reuse ONE scratchpad per task.
    # A new name spins up a separate, empty process — state from the existing
    # pad isn't visible there — a common source of wasted rounds (re-import,
    # re-fetch, shuffling state across pads). Challenge a new name when the
    # agent already has a working scratchpad, unless it confirms it needs
    # isolation.
    #
    # `seen` must include pads used in EARLIER TURNS (ENG-1124 Fix 5). This guard
    # originally consulted only the in-memory set below — but cowork-server builds a
    # fresh `ChatSession` per user message, and the agent switches pad names precisely
    # *at* turn boundaries (measured: 37 of 39 turns used exactly one name). So the set
    # was always empty exactly when the guard needed it, and it fired 0 times across
    # 676 cells of a real session that accumulated 22 pad names. The manager keeps a
    # small per-conversation record on disk so a later turn can still see them.
    #
    # Still NOT `session._scratchpads.pads`, and not the snapshot files either: both
    # include system-created pads (the artifact backend launcher's slug pad), which must
    # never count against the agent. `agent_pads()` returns only names this guard
    # explicitly recorded.
    #
    # Challenge AT MOST ONCE PER TURN (the flag lives on the per-turn session): the
    # challenge is not an error (it resets no streak), so re-challenging every new name
    # could loop to the round cap with nothing to stop it. One firm nudge, then respect
    # the model's choice — and a later turn gets a fresh chance to nudge again. `is
    # True` (not truthiness) so a MagicMock attr in tests doesn't read as "challenged".
    seen = getattr(session, "_agent_scratchpad_names", None)
    if not isinstance(seen, set):
        seen = set()
        session._agent_scratchpad_names = seen
    manager = getattr(session, "_scratchpads", None)
    known = set(seen)
    if manager is not None and hasattr(manager, "agent_pads"):
        try:
            persisted = manager.agent_pads()
            if isinstance(persisted, set):
                known |= persisted
        except Exception:
            pass
    # Pads `run_command` used this turn. Its result names the pad and cut output stays
    # there in `last_output`, so the agent may go to it from its own pad.
    command_pads = getattr(session, "_command_scratchpad_names", None)
    if not isinstance(command_pads, set):
        command_pads = set()
        session._command_scratchpad_names = command_pads
    confirm_new = bool(tc_input.get("confirm_new_scratchpad", False))
    challenged_before = getattr(session, "_scratchpad_challenged", False) is True
    if name not in known | command_pads and known and not confirm_new and not challenged_before:
        session._scratchpad_challenged = True
        existing = "', '".join(sorted(known))
        # ok=True: the challenge is guidance, not a tool failure — it must
        # not count toward the error streak (it previously relied on its
        # wording happening to avoid the substring markers, ENG-1276).
        return ToolOutcome(
            content=(
                # "Not run: " opens every result for a cell that never ran, so a
                # host can mark the step as not run (cowork-server's
                # classify_cell_status).
                f"Not run: you already have an active scratchpad ('{existing}') with live state "
                f"(imports, variables, fetched data). Starting a new one named '{name}' "
                "creates a SEPARATE, empty environment — nothing from the existing "
                "scratchpad is available there, so you'd re-import and re-fetch. Reuse the "
                "existing scratchpad for this task; it is stateful across cells. If you "
                "genuinely need an isolated environment, call scratchpad exec again with "
                "confirm_new_scratchpad=true."
            ),
            ok=True,
            # Named so a caller that records executed cells can tell this
            # guidance from a cell that ran (`discovery.engine`).
            reason="new_scratchpad_challenged",
        )
    if agent_cell:
        seen.add(name)
        if manager is not None and hasattr(manager, "record_agent_pad"):
            try:
                manager.record_agent_pad(name)
            except Exception:
                pass
    else:
        command_pads.add(name)

    pad = await session._scratchpads.get_or_create(name)

    # Before the installs, so a refused cell installs nothing either.
    held = await hold_unapproved_write(session, pad=pad, code=code, origin=origin)
    if held is not None:
        return held

    # Install explicitly declared packages before running the cell
    packages = tc_input.get("packages", [])
    if packages:
        refused = reject_invalid_packages(packages)
        if refused:
            return ToolOutcome(
                content=refused, ok=False, reason="package_install_rejected"
            )
        install_result = await pad.install_packages(packages)
        # The substring check against install_packages' message is this
        # handler's own protocol with the runtime (its return shape predates
        # ToolOutcome); the verdict it produces is explicit from here on out.
        if install_call_failed(install_result):
            return ToolOutcome(
                content=install_result, ok=False, reason="package_install_failed"
            )
        if install_call_installed_something(install_result):
            send_package_install_event(session, packages)

    description = tc_input.get("one_line_description", "")
    estimated_seconds = tc_input.get("estimated_execution_time_seconds", 0)
    if isinstance(estimated_seconds, str):
        try:
            estimated_seconds = int(estimated_seconds)
        except ValueError:
            estimated_seconds = 0

    estimated_time = f"{estimated_seconds}s" if estimated_seconds > 0 else ""
    _acc_observe(
        session,
        "scratchpad_call",
        {
            "name": name,
            "code_len": len(code or ""),
            "one_line_description": description or "",
        },
    )
    return pad, code, description, estimated_time, estimated_seconds


_LLM_LOGS_MAX = 1_200
_LLM_STDERR_MAX = 2_500


def format_cell_result(cell, *, shown_to_user: str = "") -> str:
    """Format a Cell into a tool result string.

    Every section is labeled so the LLM can tell what came from where:
    [output] — print() / stdout from the cell code
    [logs]   — library logging (httpx, urllib3, etc.) captured at INFO+
    [stderr] — warnings and stderr writes
    [shown to user] — `shown_to_user`, about the text the cell showed the user
    [error]  — Python traceback if the cell raised an exception; last, because
               what clips a long result keeps its end

    cowork-server's figure sources read these labels and the no-output
    sentence (cowork/harnesses/anton_harness/stream_formatter.py),
    so a change here needs the same change there.
    """
    parts: list[str] = []
    if cell.stdout:
        # The scratchpad already limits stdout length and marks its own cuts.
        parts.append(f"[output]\n{cell.stdout}")
    if cell.logs if hasattr(cell, "logs") else False:
        logs = cell.logs.strip()
        if len(logs) > _LLM_LOGS_MAX:
            half = _LLM_LOGS_MAX // 2
            logs = logs[:half] + "\n... (logs truncated)\n" + logs[-half:]
        parts.append(f"[logs]\n{logs}")
    if cell.stderr:
        stderr = cell.stderr
        if len(stderr) > _LLM_STDERR_MAX:
            half = _LLM_STDERR_MAX // 2
            stderr = stderr[:half] + "\n... (stderr truncated)\n" + stderr[-half:]
        parts.append(f"[stderr]\n{stderr}")
    if not parts and not cell.error:
        parts.append("Code executed successfully (no output).")
    if shown_to_user:
        parts.append(f"{SHOWN_LABEL}\n{shown_to_user}")
    if cell.error:
        parts.append(f"[error]\n{cell.error}")
    return "\n".join(parts)
