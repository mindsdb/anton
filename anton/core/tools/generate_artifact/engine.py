"""Async tool-call loop(s) that drive the inner generation LLM.

For html-app: single loop.
For fullstack-stateless-app and fullstack-stateful-app:
  1. One-shot planning call → OpenAPI specification (JSON, kept in memory).
  2. asyncio.gather → backend loop + frontend loop in parallel.

The sub-generator reaches real data itself through the `scratchpad` sub-tool,
guided by the free-form `## Data` section of the brief (which names the
scratchpads/cells the main agent already used). The engine no longer fabricates
test data or pre-pickles variables.

The loop protocol is Anthropic tool-use / tool-result blocks, which both
providers Anton ships (AnthropicProvider, OpenAIProvider) accept on input.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

from anton.core.artifacts.internal_files import API_SPEC_FILENAME, PRD_FILENAME
from anton.core.artifacts.models import GENERATOR_ARTIFACT_TYPES
from anton.core.backends.sandbox import cell_sandbox_of
from anton.utils.datasources import scrub_credentials
from anton.core.llm.client import asked_model, routed_model
from anton.core.llm.effort import WRITE_BUDGET_BY_EFFORT, client_stream_budget
from anton.core.llm.structured import looks_truncated
from anton.core.utils.scratchpad import CELL_NOT_RUN_REASONS, scratchpad_action

from . import sub_tools
from .debug_trace import NullTrace
from .spend import WIND_DOWN_ROUNDS
from .state import GEN_WRITE_MAX_TOKENS, SPEC_MAX_TOKENS, SPEC_MAX_TOKENS_RETRY, BrowserCheckFailed, SkippedStep
from .streaming import _call_with_stream_retry, _drain_stream
from .verifiers import normalise_api_path
from .prompts import (
    FULLSTACK_FRONTEND_TARGET,
    HTML_APP_DEFAULT_PRIMARY,
    build_api_spec_instruction,
    build_api_spec_prompt,
    build_backend_kickoff,
    build_backend_system_prompt,
    build_frontend_kickoff,
    build_frontend_system_prompt,
    build_subagent_system_prompt,
    build_user_kickoff,
)

if TYPE_CHECKING:
    import threading
    from collections.abc import Mapping

    from anton.chat_session import ChatSession
    from anton.core.tools.tool_handlers import PageKey

logger = logging.getLogger(__name__)

# Higher than the old 12 because the sub-generator also spends rounds on
# scratchpad calls (pulling/rebuilding data) on top of writing files, and higher
# than 16 because a file is now built in chunks (`mode="a"`) rather than in one
# call — head, sections, scripts and closing tags each cost a round unless the
# model batches them. One shared cap: it also gates `fetch_data_sample`, and a
# runaway there is bounded by DATA_LOOP_MAX anyway.
MAX_ROUNDS = 20


# Rejections specific to the file-body protocol (see sub_tools.extract_file_body).
# Every one of them says "nothing was written": the model's next move depends on
# whether the file moved, and leaving that to inference is how `mode="a"`
# duplicates content.
#
# The truncation wording lives in `extract_file_body` instead of here, because
# only the parser knows whether the end marker is missing because the reply was
# cut off or because the model forgot the line — and those need opposite
# instructions (re-send smaller vs. add one line).

_BODY_WITHOUT_CALL_MSG = (
    "Your reply contained a file body but no `write_file` call, so nothing was "
    "written. Both halves are required: the body as text between the markers, "
    "and the call naming the path. The body you just produced is still in the "
    "conversation above — do NOT repeat it. Just make the `write_file` call "
    "for it now."
)

# Answers the OTHER tool calls of a reply that carried a body but no
# `write_file`: every `tool_use` in the history needs its `tool_result`, or the
# next request is rejected by the provider (Anthropic: orphan tool_use; OpenAI:
# assistant tool_calls without the tool messages). `finish` in particular is
# refused rather than accepted — see the branch that uses these.
_NOT_RUN_BODY_UNWRITTEN_MSG = (
    "Not executed: this reply carried a file body without a `write_file` "
    "call, so nothing was written and no other call ran. Make the "
    "`write_file` call for that body first."
)
_FINISH_REFUSED_BODY_UNWRITTEN_MSG = (
    "Not accepted: this reply carried a file body without a `write_file` "
    "call, so the file is not on disk yet. Make the `write_file` call for "
    "that body, then call `finish`."
)

_ONE_WRITE_PER_REPLY_MSG = (
    "Error: more than one `write_file` in this reply, and a reply carries only "
    "one file body, so nothing was written. Write one file (or one appended "
    "part) per reply."
)

_CONTENT_ARG_MSG = (
    "Error: `write_file` takes no `content` argument, so nothing was written. "
    f"Put the file content in your reply as text between "
    f"`{sub_tools.FILE_BEGIN_MARKER}` and `{sub_tools.FILE_END_MARKER}`, and "
    "call `write_file` with the path only."
)


def _scratchpads_context(session) -> str:
    """Render the pads the calling agent ran, for the gathering kickoff.

    Names come from where the single-scratchpad guard looks
    (`session._agent_scratchpad_names` plus the manager's persisted
    `agent_pads()`), so the list is exactly the set a new name would be
    refused against; system pads (the backend launcher's) are not in it.
    Cell counts and the last description come from the loaded runtimes when
    present. Best-effort: a session without a manager renders nothing.
    """
    names: set[str] = set()
    seen = getattr(session, "_agent_scratchpad_names", None)
    if isinstance(seen, set):
        names |= {n for n in seen if isinstance(n, str)}
    manager = getattr(session, "_scratchpads", None)
    if manager is not None and hasattr(manager, "agent_pads"):
        try:
            persisted = manager.agent_pads()
            if isinstance(persisted, set):
                names |= persisted
        except Exception:
            pass
    if not names:
        return ""
    try:
        loaded = dict(getattr(manager, "pads", None) or {})
    except Exception:
        loaded = {}
    pads: list[tuple[str, int, str]] = []
    for name in sorted(names):
        runtime = loaded.get(name)
        cells = list(getattr(runtime, "cells", None) or []) if runtime is not None else []
        last = ""
        for cell in reversed(cells):
            desc = getattr(cell, "description", "") or ""
            if desc:
                last = desc
                break
        pads.append((name, len(cells), last))
    from .discovery.prompts import render_scratchpads_context

    return render_scratchpads_context(pads)


def _output_token_cap(session) -> int | None:
    """The client's effective output cap, or None when it cannot be read.

    Reads the public `max_tokens` property of `anton/core/llm/client.py`,
    exposed for exactly this comparison. In tests the session is an
    `AsyncMock` where the attribute exists and is truthy but is not a number,
    so the type check is mandatory: without it the detection would fire on
    every test.
    """
    cap = getattr(getattr(session, "_llm", None), "max_tokens", None)
    return cap if isinstance(cap, int) and cap > 0 else None


_WIND_DOWN_MSG = (
    "This turn is out of budget. Close the file you are writing NOW: if a final "
    "part is still needed, send it as one more body plus its `write_file` call, "
    "then call `finish`. Do not start anything new and do not verify what you "
    "wrote."
)

_SPEC_NO_TOOLS_NUDGE = (
    "\n\nDo NOT call any tool on this step. The tools stay declared for the "
    "conversation as a whole; here the only valid reply is the document "
    "itself as text."
)

_SPEC_COMPACT_NUDGE = (
    "\n\nIMPORTANT: your previous answer was cut off by the output limit "
    "before it reached the end, so it was discarded. Write the whole "
    "specification again, and make it fit: no preamble, no restating the "
    "brief or the PRD back at me, no worked examples, short lines. A complete "
    "structure matters far more than depth in any one section."
)


def _budget_for_effort(
    session: "ChatSession", floor: int, role: str, *, by_effort: Mapping[str, int] | None = None
) -> int:
    """``floor``, or the streamed budget the client gives ``role`` at its effort when that is larger.

    Hidden thinking spends from the same budget as the answer, and at the top
    efforts it outgrows the fixed ones: measured 2026-10-24 on `sonnet-5-5` at
    max, a spec call spent all of 16384 and every write round all of 20480
    thinking, and wrote nothing. The effort table only raises a budget, so high
    and below keep the fixed ones. ``by_effort`` is the table, when the call
    needs another one (`WRITE_BUDGET_BY_EFFORT` for a write round).
    """
    return max(floor, client_stream_budget(getattr(session, "_llm", None), role, by_effort=by_effort))


async def _plan_whole_document(
    session: "ChatSession",
    *,
    system: str,
    user: str,
    node_label: str,
    trace=None,
    on_retry=None,
    messages: list[dict] | None = None,
    tools: list[dict] | None = None,
    on_text=None,
) -> tuple[str, str | None]:
    """One planning call for a whole specification, retried once asking for a compact version.

    At high and below the retry also gets more room (16384, then 20480).
    Above high, on an endpoint that takes large outputs, both tries get the
    role's effort budget instead.

    Returns ``(body, error)``; exactly one of the two is set.

    ``messages``, when given, is the shared history of phases A-D and this
    call APPENDS its instruction to it rather than starting a conversation:
    the spec nodes are the last ones that see the source material, and what
    they carry forward is all the generation nodes will get. ``tools`` must
    then be non-empty — the history contains tool_use/tool_result blocks and
    the API rejects a request carrying those with no tools declared.

    Without ``messages`` the call keeps its original one-message shape, which
    is the cold-start path: the context was rebuilt from disk and there is no
    history to continue.

    A tool call is refused once and then fails the node. Availability is
    enforced in code now (the array is fixed for the whole shared-prefix
    region), so a spec node can be handed a call it must not run; letting it
    argue costs a full re-send of the shared history per round, the most
    expensive round in the pipeline. The refusal deliberately does NOT consume
    a rung of the budget ladder — that ladder exists for cut answers, and
    spending it here would leave a genuinely truncated spec with no room left
    to retry.

    A spec is produced by a single call, so — unlike the file-writing loop —
    there is no chunk boundary to append at and a cut answer cannot be
    continued. It has to be re-asked, and the re-ask must CHANGE the call or it
    dies identically (measured for the main loop's own recovery,
    ``session._recover_truncated_stream``): the budget goes up AND the model is
    told to write compactly.

    A truncated document is never returned. Both generators consume the spec as
    their requirements, and `_spec_context` hands it to them verbatim, so half a
    spec means half a system built with nothing anywhere reporting that
    something was lost. That silent loss is the damage, not the missing length.

    Truncation is detected with the shared `looks_truncated`, which also honours
    ``stop_reason`` — the gateway reports it correctly, and a token count alone
    cannot see a cut that stopped just under the cap.
    """
    trace = trace or NullTrace()
    budgets = (
        _budget_for_effort(session, SPEC_MAX_TOKENS, "planning"),
        _budget_for_effort(session, SPEC_MAX_TOKENS_RETRY, "planning"),
    )
    response = None
    extra = ""
    attempt = 0
    refused_once = False
    while attempt < len(budgets):
        budget = budgets[attempt]
        if attempt > 0 and on_retry is not None:
            on_retry()
        instruction = {"role": "user", "content": user + extra}
        call_messages = (
            [*messages, instruction] if messages is not None else [instruction]
        )
        response = await _drain_stream(session._llm.plan_stream(
            system=system, messages=call_messages, max_tokens=budget, tools=tools,
        ), on_text)
        trace.llm_call(
            node=node_label, method="plan", system=system,
            messages=call_messages, response=response, attempt=attempt,
            model=asked_model(session._llm, "planning"),
        )

        if getattr(response, "tool_calls", None):
            for tc in response.tool_calls:
                trace.tool_rejected(
                    node=node_label, tool=getattr(tc, "name", "?"),
                    reason="tool calls are not available on a specification step",
                    )
            if refused_once:
                return "", (
                    f"{node_label}: the model kept calling tools instead of "
                    "writing the document."
                )
            refused_once = True
            extra = _SPEC_NO_TOOLS_NUDGE
            continue  # same rung: a refusal is not a truncation

        if not looks_truncated(response, budget):
            return (response.content or "").strip(), None
        extra = _SPEC_COMPACT_NUDGE
        attempt += 1

    used = getattr(getattr(response, "usage", None), "output_tokens", None)
    return "", (
        f"{node_label}: the specification hit the output limit "
        f"({used} tokens against a {budgets[-1]} budget) and was "
        "still incomplete after a retry asking for a compact version."
    )


def _load_prd(state) -> None:
    """Load the confirmed PRD from the artifact folder, when there is one.

    Read here rather than accepted as a tool parameter: the handler already
    resolves the artifact folder from `slug`, so the file needs no addressing
    and the LLM-facing schema stays at `slug` + `context`. The calling agent
    cannot forget to pass it, mis-transcribe it, or paraphrase it — the
    document the user accepted is the one that arrives.

    Every failure mode degrades to "no PRD" instead of stopping the run:
    an agent may legitimately skip the PRD step, artifacts created before
    the PRD step existed have no `prd.md`, and a file that cannot be read must not cost a
    generation that `context` alone can still complete. Which of the two
    modes ran is recorded, so a wrong-looking artifact can be traced back to
    the requirements it was actually built from.
    """
    path = state.artifact_path / PRD_FILENAME
    try:
        if not path.is_file():
            state.record("read_prd", "skipped", f"no {PRD_FILENAME} in the artifact folder")
            return
        body = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        state.record("read_prd", "error", f"{PRD_FILENAME} could not be read: {exc}")
        return
    if not body:
        state.record("read_prd", "skipped", f"{PRD_FILENAME} is empty")
        return
    state.prd = body
    state.record("read_prd", "done", f"{len(body)} chars from {PRD_FILENAME}")


def _load_api_spec(state) -> None:
    """Read `openapi.json` back into `state.api_spec` on a resumed generation.

    `_make_api_spec` writes the file and sets the field in the same breath,
    and nothing read it back: a run entering at `resume_generate` handed
    both generators `{}` as the API specification, probed no GET route
    after launch, and skipped the contract check as "no contract" (I-48).
    Same failure discipline as `_load_prd`: a missing or unreadable file is
    recorded and the run goes on with what it has — the file's absence at
    this entry is itself the thing worth seeing in the trace.
    """
    path = state.artifact_path / API_SPEC_FILENAME
    try:
        if not path.is_file():
            state.record("read_api_spec", "skipped", f"no {API_SPEC_FILENAME} in the artifact folder")
            return
        body = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        state.record("read_api_spec", "error", f"{API_SPEC_FILENAME} could not be read: {exc}")
        return
    if not body:
        state.record("read_api_spec", "skipped", f"{API_SPEC_FILENAME} is empty")
        return
    state.api_spec = body
    if API_SPEC_FILENAME not in state.internal_files:
        state.internal_files.append(API_SPEC_FILENAME)
    state.record("read_api_spec", "done", f"{len(body)} chars from {API_SPEC_FILENAME}")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


async def generate(
    *,
    session: "ChatSession",
    slug: str,
    artifact_path: Path,
    artifact_type: str,
    user_request: str,
    agent_understanding: str,
    known_data: str = "",
    user_preferences: str = "",
    user_language: str = "",
    primary: str | None = None,
    progress: "asyncio.Queue[str | None] | None" = None,
    attachments: "list[str] | tuple[str, ...]" = (),
    previous_page: "tuple[PageKey, str] | None" = None,
    page_lock: "threading.Lock | None" = None,
    abandoned: "threading.Event | None" = None,
) -> "dict | str | BrowserCheckFailed":
    """Run the whole artifact pipeline: gather, agree, specify, build.

    Returns a result dict carrying a ``status``, a single error string
    naming the node where the machine stopped, or ``BrowserCheckFailed``
    when an html-app's last build failed only its browser check and its
    page waits on disk for the agent to repair.

    Where the run STARTS is decided here, from what the artifact folder
    already holds. Two independent checks, neither of which guesses intent
    from free text: `user_request` says whether this is the same work, and
    the recorded stage says how far the previous call got. See
    `discovery/checkpoint.py`.

    ``progress``, when given, receives one user-facing line per step start
    (see ``GenState.step_started``). Optional so the non-streaming callers —
    ``bench_generate.py``, tests — need no channel to drain.

    ``attachments`` are absolute paths of files the user attached to the
    conversation (S-01); see `attachments.py` for what happens to each kind.

    ``previous_page`` is the artifact's main page as the turn found it, which
    each build's browser check is compared with. ``page_lock`` and
    ``abandoned`` are shared with the tool handler, which puts the page back
    for a run the turn gave up on (`GenState.page_lock`).
    """
    from .attachments import KIND_DATA, resolve_attachments
    from .discovery import checkpoint as cp
    from .orchestrator import (
        _artifact_skills, _datasource_catalog, _project_rules, _skipped_steps_list, run, with_skipped_steps,
    )
    from .spend import SpendGuard
    from .state import GenState
    from .debug_trace import make_trace

    if artifact_type not in GENERATOR_ARTIFACT_TYPES:
        return f"Error: unsupported artifact type: {artifact_type!r}"

    trace = make_trace()
    trace.run_start(
        slug=slug,
        artifact_type=artifact_type,
        artifact_path=artifact_path,
        user_request=user_request,
        agent_understanding=agent_understanding,
        user_language=user_language,
        is_fullstack=artifact_type != "html-app",
    )

    state = GenState(
        session=session,
        artifact_type=artifact_type,
        artifact_path=artifact_path,
        slug=slug,
        primary=primary,
        user_request=user_request,
        agent_understanding=agent_understanding,
        # Scrubbed once here: it reaches every step's prompt and is saved in
        # discovery.json, and the agent may have pasted a credential with it.
        known_data=scrub_credentials(known_data),
        user_preferences=user_preferences,
        user_language=user_language,
        datasource_catalog=_datasource_catalog(session),
        project_rules=_project_rules(session),
        artifact_skills=_artifact_skills(session),
        scratchpads_context=_scratchpads_context(session),
        trace_log=trace,
        progress=progress,
        spend=SpendGuard(session=session),
        act_first=bool(getattr(session, "act_first", False)),
        previous_page=previous_page,
    )
    if page_lock is not None:
        state.page_lock = page_lock
    if abandoned is not None:
        state.abandoned = abandoned
    # The fence in `resolve_attachments` needs the workspace the paths are
    # supposed to be inside of; a session without one (bench, some tests)
    # gets the strict reading, not a permissive one.
    ws_base = getattr(getattr(session, "_workspace", None), "base", None)
    # The artifacts root is anton's own, so an image `generate_image` saved
    # there can go into the page.
    artifacts_root = getattr(getattr(session, "_workspace", None), "artifacts_dir", None)
    kept, dropped = resolve_attachments(
        attachments,
        workspace=ws_base if isinstance(ws_base, Path) else None,
        policy=cell_sandbox_of(getattr(session, "_scratchpads", None)),
        owned_roots=(artifacts_root,) if isinstance(artifacts_root, Path) else (),
    )
    state.attachments = kept
    if kept or dropped:
        state.record(
            "attachments", "done" if kept else "skipped",
            "; ".join([*(f"{a.name} ({a.kind})" for a in kept), *dropped]),
        )

    stored = cp.load(artifact_path)
    entry = cp.decide_entry(
        stored, request_fp=cp.request_fingerprint(user_request)
    )
    state.record("entry", entry, "" if stored is None else stored.pipeline_stage)
    if entry != cp.ENTRY_FULL and stored is not None:
        _restore(state, stored, entry=entry)
        _load_prd(state)
        # Only where the spec phase is skipped: every other entry rewrites
        # the contract in `_make_api_spec`, and `_invalidate_specs` has
        # already removed a stale one from disk before then.
        if entry == cp.ENTRY_GENERATE and state.is_fullstack:
            _load_api_spec(state)

    # `elicit()` is called from inside the FSM task while the tool handler is
    # draining the progress queue, so the two have to be told about each
    # other; the channel is the only thing they share.
    session._artifact_progress = progress
    try:
        from . import fast_static

        # A resume restores a half-built contract the full pipeline continues;
        # a new iteration on a finished build is fresh work, which the fast
        # path handles as it does a first call.
        if (entry not in (cp.ENTRY_CONFIRM, cp.ENTRY_SPEC, cp.ENTRY_GENERATE)
                and state.act_first
                and all(attachment.kind == KIND_DATA for attachment in state.attachments)
                and fast_static.fits(state) and await fast_static.prepare(state)):
            result = await fast_static.run(state)
            if result is None:
                fast_static.reset_discovery(state)
                result = await run(state, entry=entry)
        else:
            result = await run(state, entry=entry)
    except BaseException as exc:
        # A crash is a run outcome too. Without this the trace file simply
        # stops mid-run with no terminal record, and nothing reading it can
        # tell a crash apart from a session that was killed — which is the
        # one distinction you need when a run ends unexpectedly.
        trace.run_result(ok=False, error=f"{type(exc).__name__}: {exc}")
        if isinstance(exc, Exception) and state.skipped_steps:
            # The handler quotes a crash with its notes, so this one names
            # the steps the page builder skipped before it.
            exc.add_note(_skipped_steps_list(state=state))
        raise
    finally:
        session._artifact_progress = None
    # The one place every ending of the run passes, so none drops a skipped step.
    result = with_skipped_steps(state=state, result=result)
    if isinstance(result, str):
        trace.run_result(ok=False, error=result)
    elif isinstance(result, BrowserCheckFailed):
        trace.run_result(ok=False, error=result.error)
    else:
        # Without the screenshot: the trace would write its whole base64,
        # up to a megabyte, on every run. The handler takes it out of the
        # result before the agent sees the JSON.
        trace.run_result(ok=True, result={k: v for k, v in result.items() if k != "screenshot"})
    _record_page_check(session, state=state, result=result)
    return result


def _record_page_check(session, *, state, result: "dict | str | BrowserCheckFailed") -> None:
    """Tell the session how this run left its page: its last browser check,
    or `unverified` when the run wrote a page no browser loaded. A run that
    wrote no page (stopped at the brief, refused, cancelled) records nothing.

    The page is the one the run builds and verifies: the html-app's primary,
    or the fullstack app's frontend. When its unverified check listed what
    it still found, the agent reads that in the result's `checks_skipped`,
    which only a dict result carries, so the session records the page as
    listed and the cell checks after this run list those findings no second
    time this turn.

    A page whose last build failed its browser check is recorded under the
    file that check loaded, with the views it measured, so the cell that
    repairs that file replaces this record and is held to those views.

    The comparison of a built page (a `generated` result, or a build left
    to repair) with the page as the turn found it goes to the turn's record
    too (`TurnPages.record`), under the page the browser check loaded, and
    a page anton put back earlier this turn that the build rewrote no longer
    reads as put back, whatever the comparison says. Any other outcome keeps
    none: the state's comparison may be an earlier attempt's, or a page the
    run renamed, and the page goes back."""
    from anton.core.artifacts.page_copies import turn_pages_of
    from anton.core.tools.tool_handlers import PageKey, record_page_checks

    if isinstance(result, BrowserCheckFailed):
        key = PageKey(slug=state.slug, page=result.page)
        record_page_checks(session, checks={key: "failed"}, failed_views={key: result.views})
        turn_pages = turn_pages_of(session)
        if turn_pages is not None:
            turn_pages.record({key: result.comparison} if result.comparison is not None else {}, edited={key})
        return
    if isinstance(result, dict) and result.get("status") in ("cancelled", "needs_confirmation"):
        return
    wrote_page = any(name.endswith(".html") for name in state.files_written)
    if state.browser_status is None and not wrote_page:
        return
    key = PageKey(
        slug=state.slug,
        page=FULLSTACK_FRONTEND_TARGET if state.is_fullstack else (state.primary or HTML_APP_DEFAULT_PRIMARY),
    )
    listed = isinstance(result, dict) and state.browser_status == "unverified" and state.browser_findings_listed
    record_page_checks(
        session,
        checks={key: state.browser_status or "unverified"},
        findings_listed=frozenset({key}) if listed else frozenset(),
    )
    if not isinstance(result, dict) or result.get("status", "generated") != "generated":
        return
    turn_pages = turn_pages_of(session)
    if turn_pages is None:
        return
    browser_page = getattr(state, "browser_page", "")
    checked = PageKey(slug=state.slug, page=browser_page) if browser_page else key
    comparison = getattr(state, "comparison", None)
    turn_pages.record(
        {checked: comparison} if comparison is not None else {}, edited={checked} if wrote_page else ()
    )


def _restore(state, stored, *, entry: str = "") -> None:
    """Rebuild in memory what the discovery phases produced last time.

    Everything phase E reads has to come back, not just the PRD: the
    pad-inspection step that used to reconstruct `data_notes` on a cold start
    is gone, and the PRD no longer restates the data-access code.

    `call_changed` is the only derived value — it says whether this call
    brought a correction, and it decides whether the brief is redrawn or
    reused verbatim. An optimization, never a confirmation signal.

    `entry` decides whether a call without `known_data` inherits the saved
    copy: only a call that continues the same run does. Only such a call
    inherits the steps the page builder skipped, too: it builds on the notes
    those steps left gaps in, and a new iteration gathers again.
    """
    from .discovery import checkpoint as cp

    if entry in (cp.ENTRY_CONFIRM, cp.ENTRY_SPEC, cp.ENTRY_GENERATE):
        state.skipped_steps = _saved_skipped_steps(records=stored.skipped_steps)

    state.brief = stored.brief_markdown
    state.data_notes = stored.data_notes
    state.web_notes = stored.web_notes
    state.declared_sources = list(stored.declared_sources)
    state.unverified_sources = list(stored.unverified_sources)
    state.assumptions = list(stored.assumptions)
    state.open_points = list(stored.open_points)
    state.gathering_complete = stored.gathering_complete
    state.final_artifact_type = stored.artifact_type
    # The call's own list wins: a repeat call that names files is the user
    # adding or replacing them. Only a call naming none inherits the
    # previous run's records (and their staged names).
    if not state.attachments:
        from .attachments import Attachment

        state.attachments = [
            a for a in (Attachment.from_dict(d) for d in stored.attachments) if a is not None
        ]
    state.known_data_verified = list(stored.known_data_verified)
    # Before the fingerprint: the saved fingerprint was taken over this same
    # text, so a call that omits it is not a change.
    if not (state.known_data or "").strip():
        if entry == cp.ENTRY_NEW_ITERATION:
            # The previous run finished, and new work brings its own data:
            # rows from an earlier call may be what the user asked to drop.
            # Without them nothing vouches for the sources they verified, so
            # the data loop reads those again.
            state.unverified_sources += [
                s for s in state.known_data_verified if s not in state.unverified_sources
            ]
            state.known_data_verified = []
        else:
            # The same run continuing (a confirmation, a resume after a
            # stop): its brief and PRD were drawn from these rows.
            state.known_data = stored.known_data
    state.call_changed = stored.call_fingerprint != cp.call_fingerprint(
        state.agent_understanding, state.known_data, state.user_preferences,
        state.user_language,
    )


def _saved_skipped_steps(*, records: list) -> list[SkippedStep]:
    """The skipped steps a checkpoint saved, leaving out a record that isn't
    one, as `checkpoint.load` leaves out a file it can't use."""
    steps: list[SkippedStep] = []
    for record in records:
        try:
            steps.append(SkippedStep.model_validate(record))
        except ValueError:
            continue
    return steps


# ---------------------------------------------------------------------------
# Pre-generation steps
# ---------------------------------------------------------------------------


async def _generate_api_spec(
    session: "ChatSession",
    context: str,
    *,
    stateless: bool = False,
    trace=None,
    node_label: str = "make_api_spec",
    on_retry=None,
    messages: list[dict] | None = None,
    tools: list[dict] | None = None,
    system_override: str | None = None,
    project_rules: str = "",
    on_text=None,
) -> str:
    """One-shot planning call → OpenAPI specification (JSON).

    ``messages`` and ``system_override`` are the hot path: the node continues
    the shared history under the region's single system prompt, and the step
    message is the instruction alone — the PRD and `spec.md` are already in
    that history as the model's own replies (`write_prd` and
    `orchestrator._write_tech_spec` add them). They travel together: a history
    sent under a different system prompt would discard the prefix cache the
    shared region exists to keep. Without ``messages`` the cold-start prompt
    carries the assembled context in front of the same instruction, and
    ``project_rules`` in its system prompt (the hot path's carries them
    already).

    The reply is parsed and checked for shape (`_api_spec_problem`), and its
    paths against the ones `spec.md` lists under `## Backend` when ``context``
    carries that section. A reply that is not a usable document is asked for
    once more with the problem named; the second failure ends the node.
    """
    if messages is not None and system_override is not None:
        system = system_override
        user = build_api_spec_instruction(stateless=stateless)
    else:
        system, user = build_api_spec_prompt(
            context, stateless=stateless, project_rules=project_rules
        )
    declared = _declared_api_paths(context)
    if declared:
        # Naming the paths up front: told only to copy them from spec.md, the
        # model renamed them on the first attempt in most live runs.
        listed = ", ".join(f"`{p}`" for p in declared.values())
        user += (
            f"\n\n`paths` must be exactly these, character for character: {listed} "
            "(plus optional `/api/health`)."
        )
    extra = ""
    for attempt in range(2):
        if attempt and on_retry is not None:
            on_retry()
        body, error = await _plan_whole_document(
            session, system=system, user=user + extra, node_label=node_label,
            trace=trace, on_retry=on_retry, messages=messages, tools=tools,
            on_text=on_text,
        )
        if error is not None:
            # Already worded in terms of the output limit. Without this branch
            # the cut JSON would fall through to `json.loads` below and be
            # reported as "not valid JSON", pointing at the wrong cause.
            return f"Error: {error}"
        spec = _strip_code_fence(body)
        if not spec:
            problem = "the reply was empty"
        else:
            try:
                parsed = json.loads(spec)
            except json.JSONDecodeError as exc:
                problem = f"the reply is not valid JSON ({exc})"
            else:
                problem = _api_spec_problem(parsed, declared)
                if problem is None:
                    return json.dumps(parsed, indent=2, ensure_ascii=False)
        extra = (
            "\n\n## Previous reply rejected\n"
            f"It could not be used: {problem}. Reply with the corrected "
            "OpenAPI JSON document only."
        )
    return f"Error: API spec is not a usable OpenAPI document: {problem}"


_API_SPEC_METHODS = ("get", "post", "put", "patch", "delete")
# What a path IS (plain, `{name}`, `{name:conv}` or `:name` segments), not
# which characters end it: anything after the last segment is left out.
_DECLARED_PATH_RE = re.compile(
    r"\b(?:GET|POST|PUT|PATCH|DELETE)\b[*`]*\s+[*`]*"
    r"(/api(?:/(?:\{[^{}\s]+\}|:[A-Za-z_]\w*|[\w.~-]+))+)"
)
_COLON_PARAM_RE = re.compile(r"/:([A-Za-z_]\w*)")
_HEALTH_PATH = "/api/health"


# One normaliser for every path comparison in the pipeline: spec.md against
# openapi.json here, openapi.json against the generated code in `verifiers`.
_normalise_api_path = normalise_api_path


def _declared_api_paths(context: str) -> dict[str, str]:
    """The paths `spec.md` lists under `## Backend`, normalised → as written.

    Read from the assembled context, which carries `spec.md` on both the
    cold and the hot path. The section runs to the next `##` heading; a line
    counts when it names `METHOD /api/...`, in backticks or bare. Empty when
    there is no such section — the instruction then lets the model derive
    the endpoints from the PRD, and there is nothing to compare against.
    """
    match = re.search(r"^## Backend[^\n]*\n(.*?)(?=^#{1,2} |\Z)", context, re.M | re.S)
    if not match:
        return {}
    found: dict[str, str] = {}
    for raw in _DECLARED_PATH_RE.findall(match.group(1)):
        # A sentence's full stop; dots inside a path segment stay.
        path = _COLON_PARAM_RE.sub(r"/{\1}", raw.rstrip("."))
        if _normalise_api_path(path) != _HEALTH_PATH:
            found.setdefault(_normalise_api_path(path), path)
    return found


def _api_spec_problem(spec, declared: dict[str, str] | None = None) -> str | None:
    """Why a parsed document cannot serve as the API contract, or None.

    Cheap shape checks only — the generators read the document as prose, and
    `_probe_app` reads its GET paths — so the cases caught are the ones that
    would otherwise pass silently: no paths at all (nothing to probe, nothing
    to build), a path outside `/api/` (the backend verifier rejects root
    routes, so the frontend would call a path that never exists), an
    operation with no `responses` (the frontend has no shape to render).

    With ``declared`` (from `_declared_api_paths`) the document's paths must
    be exactly those, `/api/health` aside. Seen live: the document renamed
    `GET /api/rooms/{code}/state` to `GET /api/rooms/{code}`; both generators
    followed it, so the app was consistent and `spec.md` no longer described
    it. Parameter names may differ; segments may not.
    """
    if not isinstance(spec, dict):
        return "the document is not a JSON object"
    paths = spec.get("paths")
    if not isinstance(paths, dict) or not paths:
        return "`paths` is missing or empty"
    for path, ops in paths.items():
        if not str(path).startswith("/api/"):
            return f"path `{path}` is not under `/api/`"
        if not isinstance(ops, dict):
            return f"path `{path}` has no operations object"
        for method in _API_SPEC_METHODS:
            op = ops.get(method)
            if op is None:
                continue
            if not isinstance(op, dict) or not isinstance(op.get("responses"), dict) or not op["responses"]:
                return f"`{method.upper()} {path}` has no `responses`"
    if declared:
        present = {
            _normalise_api_path(p): p for p in paths if _normalise_api_path(p) != _HEALTH_PATH
        }
        # Every mismatch at once: naming one per retry leaves the rest for a
        # retry the node doesn't have.
        missing = [f"`{declared[key]}`" for key in sorted(set(declared) - set(present))]
        extra = [f"`{present[key]}`" for key in sorted(set(present) - set(declared))]
        mismatches = []
        if missing:
            mismatches.append(f"`spec.md` lists {', '.join(missing)} but the document has no such path")
        if extra:
            mismatches.append(f"the document adds {', '.join(extra)}, which `spec.md` does not list")
        if mismatches:
            return "; ".join(mismatches) + " (keep every path exactly as `spec.md` writes it)"
    return None


def _strip_code_fence(text: str) -> str:
    """Strip a leading/trailing markdown code fence if present.

    Models often wrap JSON in ```json ... ``` despite being asked for raw JSON.
    """
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    lines = lines[1:]  # drop opening ```json / ``` line
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# Generic bounded tool-call loop
# ---------------------------------------------------------------------------


async def _read_for_generator(session, artifact_path: Path, inp: dict):
    """`read_text_file` for the write loop.

    A path means what it means to `write_file`: relative to the artifact
    folder, "/index.html" included; only a path to a real place on this
    machine, or under `~`, is read where it is. A file in the folder is named relative to
    it, so the generator never sees the folder's absolute path to copy into
    `write_file`. Line numbers are never returned. The input is copied: `inp`
    already sits in the conversation history.
    """
    # Lazy import avoids a tool_handlers <-> generate_artifact cycle.
    from anton.core.tools.tool_handlers import handle_read_text_file

    raw = str(inp.get("path") or "").strip()
    path = raw
    # The handler expands `~` itself, and reports an unknown `~user`.
    if raw and not raw.startswith("~") and not sub_tools.is_host_path(raw):
        path = str(artifact_path / raw.lstrip("/"))
    return await handle_read_text_file(
        session,
        {**inp, "path": path, "line_numbers": False},
        display_root=artifact_path,
    )


def _drop_kickoff_images(messages: list[dict]) -> int:
    """Replace each image in the kickoff, `messages[0]` (a failed attempt's
    screenshot), with the note that it was removed after a refusal; return
    how many went. A kickoff without one, text or already dropped, gives 0."""
    from anton.core.artifacts.render_check import DROPPED_SCREENSHOT_PLACEHOLDER

    content = messages[0].get("content")
    if not isinstance(content, list):
        return 0
    is_image = [isinstance(b, dict) and b.get("type") == "image" for b in content]
    if any(is_image):
        note = {"type": "text", "text": DROPPED_SCREENSHOT_PLACEHOLDER}
        messages[0] = {**messages[0], "content": [note if image else b for b, image in zip(content, is_image)]}
    return sum(is_image)


async def _run_loop(
    *,
    session: "ChatSession",
    system: str,
    kickoff: str | list[dict],
    artifact_path: Path,
    node_label: str,
    attempt: int | None = None,
    trace=None,
    step_injections: list[tuple[str, str]] | None = None,
    require_files: bool = True,
    spend=None,
    on_text=None,
    skipped_steps: list[SkippedStep],
) -> dict | str:
    """Run one bounded sub-agent tool-call loop.

    ``step_injections`` is an optional list of ``(trigger_filename, message)``
    pairs. When a ``write_file`` call successfully writes ``trigger_filename``,
    ``message`` is appended to the tool-result content so the model receives
    the next-step instruction in the same turn. Each trigger fires at most once.

    Returns a result dict ``{files_written, rounds_used, summary,
    scratchpad_execs}`` on success, or a plain error string on failure.
    ``skipped_steps`` is the caller's list: the loop appends each step the
    write gate refused because the page builder only reads
    (`sub_tools.skipped_step`) as the refusal comes back, so a loop that
    ends in an error string has still recorded its refusals.
    ``scratchpad_execs`` records every scratchpad ``exec`` the loop ran —
    ``{name, code, output, ok}`` per call (``ok`` False for a cell the
    runtime reported as failed), leaving out a cell that never ran
    (``CELL_NOT_RUN_REASONS``) — so callers can hand the exact data-access
    code that ran to later FSM steps. With ``require_files=False`` a loop
    that ends without ``finish`` still returns the dict, ``finished`` False,
    so the cells it ran survive.

    ``spend``, when given, is the run's `SpendGuard`. Once the turn's ceiling
    is reached the loop tells the model to close its file and stop, and gives
    it `WIND_DOWN_ROUNDS` to do so. That counter is LOCAL: the fullstack path
    runs two of these loops at once over one guard, and a shared budget would
    leave each with about one round — not enough to both emit a final chunk
    and call `finish`.

    ``kickoff`` is the first user message: text, or content blocks when a
    retry shows the failed attempt's screenshot beside its findings. A model
    that takes no image input refuses every request carrying that image, and
    each round re-sends the kickoff, so on such a refusal the loop replaces
    the image with a note and sends the same request once more. Once that
    request goes through in round 0, which runs on the planning model, the
    session records the refusal and later attempts and checks carry no
    screenshot; a later round's refusal came from the coding model and
    drops only this loop's image. Only the kickoff's image is the loop's to
    drop, so this happens at most once per loop; a second refusal raises.
    """
    trace = trace or NullTrace()
    tools = sub_tools.tool_schemas()
    default_cap = _output_token_cap(session)
    messages: list[dict] = [{"role": "user", "content": kickoff}]

    files_written: list[str] = []
    scratchpad_execs: list[dict] = []
    finished_summary: str | None = None
    injected: set[str] = set()
    closing_rounds_left = WIND_DOWN_ROUNDS
    wind_down_announced = False
    # A body generated in a reply that forgot its `write_file`. Kept so the
    # retry only has to produce the call: re-generating 20 KB of markup to
    # recover a missing tool call would pay twice for the same file.
    pending_body: str | None = None

    for round_idx in range(MAX_ROUNDS):
        if spend is not None and spend.should_wind_down():
            if closing_rounds_left <= 0:
                return {
                    "files_written": files_written,
                    "rounds_used": round_idx,
                    "summary": finished_summary or "",
                    "scratchpad_execs": scratchpad_execs,
                    "finished": False,
                    "over_budget": True,
                }
            closing_rounds_left -= 1
            if not wind_down_announced:
                messages.append({"role": "user", "content": _WIND_DOWN_MSG})
                wind_down_announced = True
        # First round: use the planning model for highest-quality initial generation.
        # Subsequent rounds (retries, reads to keep writing) use the coding model.
        first_round = round_idx == 0
        llm_call = session._llm.plan_stream if first_round else session._llm.code_stream
        # Every round gets the raised budget, round 0 included.
        #
        # It used to be withheld from round 0: that round runs on the slower
        # planning model, and while the file body rode in a tool argument a long
        # generation meant a silent connection (4 dropped connections out of 4
        # at this budget, measured 2026-08-28). The default 8192 turned that
        # drop into a mere truncation, which the loop survives.
        #
        # The body is streamed text now, so there is no silence to survive, and
        # the low cap only did harm: measured 2026-09-15, round 0 hit exactly
        # 8192 output tokens mid-body and cost a round to nothing. The planning
        # model is also less token-efficient on this content (1.57 characters
        # per token against the coding model's 2.62), so 8192 bought it barely
        # 12 800 characters — less than an average artifact.
        budget = _budget_for_effort(
            session, GEN_WRITE_MAX_TOKENS, "planning" if first_round else "coding",
            by_effort=WRITE_BUDGET_BY_EFFORT,
        )
        # Truncation must be judged against the budget THIS round ran on.
        # Against the client default instead, every reply over 8192 tokens
        # would be called truncated and its last tool call rejected — exactly
        # the failure the raised budget exists to remove. `used_budget` is what
        # the call settled on, which differs from `budget` when the round was
        # retried after a dropped stream.
        call = functools.partial(
            _call_with_stream_retry,
            llm_call,
            system=system,
            messages=messages,
            tools=tools,
            max_tokens=budget,
            default_cap=default_cap,
            on_text=on_text,
        )
        try:
            response, used_budget = await call()
        except Exception as exc:
            from anton.core.llm.provider import is_image_refusal

            if not (is_image_refusal(exc) and _drop_kickoff_images(messages)):
                raise
            logger.info(
                "generate_artifact: the model refused the kickoff's screenshot; "
                "sending the request once more without it"
            )
            # `messages` is the list `call` holds, now without the image.
            response, used_budget = await call()
            if first_round or routed_model() is not None:
                # Round 0 runs on the planning model, the main agent's own,
                # so its checks send no screenshot either from now on. A
                # later round runs on the coding model, whose refusal says
                # nothing about the main agent's. On a builder model of its
                # own every round runs on that model, whose checks this
                # records for.
                from anton.core.tools.tool_handlers import record_render_screenshots_refused

                record_render_screenshots_refused(session)
        cap = used_budget or default_cap

        trace.llm_call(
            node=node_label,
            method="plan" if round_idx == 0 else "code",
            system=system,
            messages=messages,
            response=response,
            attempt=attempt,
            round=round_idx,
            model=asked_model(session._llm, "planning" if first_round else "coding"),
        )

        # The file body rides in the reply's TEXT now, so it is parsed once per
        # round and every `write_file` in the round reads the same result.
        # Truncation is judged here too: a body cut off by the output cap has no
        # end marker, which is a fact rather than the estimate
        # `looks_truncated` makes from `stop_reason` and the budget.
        attempted_body = sub_tools.FILE_BEGIN_MARKER in (response.content or "")
        body, body_error, notes = sub_tools.extract_file_body(
            response.content or "",
            looks_truncated=looks_truncated(response, cap or 0),
        )
        for kind in notes:
            trace.protocol_note(node=node_label, kind=kind)
        if body is None and not attempted_body and pending_body is not None:
            # The previous round produced a body and forgot the call; this is
            # the retry that supplies the call.
            body, body_error = pending_body, None

        # The turn goes into the history BEFORE any early exit below. A retry
        # has to see the body the model already produced, otherwise telling it
        # "do not repeat it" asks for something it cannot do.
        messages.append(
            {"role": "assistant", "content": sub_tools.assistant_blocks(response)}
        )

        write_calls = [tc for tc in response.tool_calls if tc.name == "write_file"]

        if attempted_body and not write_calls:
            # A body with nothing to write it. Ask for the missing half instead
            # of dropping what was generated — and skip the dispatch below,
            # which would otherwise accept a `finish` in this same reply.
            #
            # That is not a hypothetical: "final chunk plus finish in one reply"
            # is how the model normally ends. With files already written by
            # earlier rounds, `require_files` at the bottom would pass, and the
            # artifact would ship missing its last section, reported as success.
            pending_body = body
            advice = _BODY_WITHOUT_CALL_MSG if body is not None else body_error
            # The assistant turn above already holds this reply's `tool_use`
            # blocks (`finish`, `read_text_file`, ...). Each needs a `tool_result`
            # in the very next message or the provider rejects the following
            # request; without this the run died as "generator crashed" on
            # the normal "final chunk plus finish" ending whenever the model
            # forgot the call.
            answers: list[dict] = []
            for tc in response.tool_calls:
                if tc.parse_error:
                    answers.append(sub_tools.malformed_input_result(tc))
                    continue
                refusal = (
                    _FINISH_REFUSED_BODY_UNWRITTEN_MSG if tc.name == "finish"
                    else _NOT_RUN_BODY_UNWRITTEN_MSG
                )
                answers.append(sub_tools.tool_result(tc.id, refusal))
            messages.append({
                "role": "user",
                "content": answers + [{"type": "text", "text": advice}] if answers else advice,
            })
            continue

        if not response.tool_calls:
            tail = (response.content or "").strip()
            if not require_files:
                # A fetch that ended in prose still ran its cells; they are
                # what the caller judges, not the missing `finish`.
                return {
                    "files_written": files_written,
                    "rounds_used": round_idx + 1,
                    "summary": tail[:300],
                    "scratchpad_execs": scratchpad_execs,
                    "finished": False,
                }
            return (
                f"generator stopped without writing files "
                f"(round {round_idx + 1}/{MAX_ROUNDS}). "
                f"Last output: {tail[:300]!r}"
            )

        result_blocks: list[dict] = []
        write_failed_in_batch = False
        finish_result_entries: list[tuple[int, str]] = []
        for tc in response.tool_calls:
            if tc.parse_error:
                if tc.name == "write_file":
                    write_failed_in_batch = True
                result_blocks.append(sub_tools.malformed_input_result(tc))
                continue

            name = tc.name
            inp = tc.input or {}

            if name == "finish":
                summary = str(inp.get("summary") or "").strip()
                finished_summary = summary or "(no summary)"
                finish_result_entries.append((len(result_blocks), tc.id))
                result_blocks.append(sub_tools.tool_result(tc.id, "ok"))
            elif name == "write_file":
                if len(write_calls) > 1:
                    # One reply carries one body, so a second call has nothing
                    # to write. Refuse both rather than guess which one meant it.
                    write_failed_in_batch = True
                    result_blocks.append(sub_tools.tool_result(tc.id, _ONE_WRITE_PER_REPLY_MSG))
                    continue
                if "content" in inp:
                    write_failed_in_batch = True
                    result_blocks.append(sub_tools.tool_result(tc.id, _CONTENT_ARG_MSG))
                    continue
                if body is None:
                    write_failed_in_batch = True
                    result_blocks.append(sub_tools.tool_result(tc.id, body_error))
                    continue
                res = sub_tools.write_file(
                    artifact_path,
                    inp.get("path", ""),
                    body,
                    mode=inp.get("mode", "w"),
                )
                msg = res["message"]
                if res.get("ok"):
                    pending_body = None
                    written = res["written"]
                    if written not in files_written:
                        files_written.append(written)
                    trace.file_written(node=node_label, path=written)
                    for trigger, inject_msg in (step_injections or []):
                        if written == trigger and inject_msg not in injected:
                            injected.add(inject_msg)
                            msg = f"{msg}\n\n{inject_msg}"
                else:
                    write_failed_in_batch = True
                result_blocks.append(sub_tools.tool_result(tc.id, msg))
            elif name == "read_text_file":
                outcome = await _read_for_generator(session, artifact_path, inp)
                # The filter the main loop gives read_text_file results, so a
                # saved secret in a read file reaches the builder as its marker.
                result_blocks.append(sub_tools.tool_result(tc.id, scrub_credentials(outcome.content)))
            elif name == "scratchpad":
                # The sub-generator pulls or rebuilds the data described in
                # the brief's `## Data` section. With write approval on, the
                # write gate refuses, with no card, a cell that would need one,
                # and the loop records it in the caller's list of skipped
                # steps. Lazy import avoids a tool_handlers <->
                # generate_artifact cycle.
                from anton.core.tools.tool_handlers import handle_scratchpad

                outcome = await handle_scratchpad(session, inp, origin="page_builder")
                skipped = sub_tools.skipped_step(outcome=outcome, inp=inp)
                if skipped is not None:
                    skipped_steps.append(skipped)
                content = sub_tools.unwrap_outcome(outcome)
                # A cell that never ran, such as a write the user didn't
                # approve, is no data-access code for later steps to reuse.
                ran = getattr(outcome, "reason", "") not in CELL_NOT_RUN_REASONS
                if scratchpad_action(inp) == "exec" and ran:
                    scratchpad_execs.append(
                        {
                            "name": str(inp.get("name") or ""),
                            "code": str(inp.get("code") or ""),
                            "output": sub_tools.result_text(content),
                            # A cell the runtime reported as failed is no
                            # working access code: the fetch verdict and the
                            # notes renderer read this.
                            "ok": getattr(outcome, "ok", None) is not False,
                        }
                    )
                trace.scratchpad(node=node_label, input=inp, output=content)
                result_blocks.append(sub_tools.tool_result(tc.id, content))
            else:
                result_blocks.append(sub_tools.tool_result(
                    tc.id,
                    f"Error: unknown sub-tool `{name}`. "
                    "Use write_file, read_text_file, or finish.",
                ))

        if write_failed_in_batch and finish_result_entries:
            # Never accept `finish` in the same reply as a failed `write_file`:
            # the model declared completion before seeing the write failure.
            finished_summary = None
            for idx, tc_id in finish_result_entries:
                result_blocks[idx] = sub_tools.tool_result(
                    tc_id,
                    "Error: finish refused because write_file failed in this reply. "
                    "Fix the write_file error before calling finish.",
                )

        # Round accounting rides on the same user message as the tool results.
        # The model has no other way to see the budget, and without it the
        # measured failure mode is spending the last rounds on self-checks and
        # dying at the cap with a finished file. Appended
        # as a trailing text block: both providers accept text after
        # tool_result blocks, and appending never invalidates the prefix cache.
        rounds_left = MAX_ROUNDS - round_idx - 1
        note = f"[{rounds_left} round(s) left in this task"
        if 0 < rounds_left <= 5:
            note += (
                " — wrap up NOW: close any open tags and call `finish`. "
                "Do not spend the remaining rounds on checks"
            )
        note += "]"
        messages.append(
            {"role": "user", "content": result_blocks + [{"type": "text", "text": note}]}
        )

        if finished_summary is not None:
            break
    else:
        # Budget exhausted without `finish`. A missing `finish` call is not
        # evidence the files are bad — when the loop DID write files, hand
        # them to the caller and let the verifier judge them (seen live: a
        # complete 48 KB page was deleted and regenerated because the model
        # burned its last rounds self-checking). The
        # `finished` flag tells the caller how the loop ended.
        if not files_written and require_files:
            return (
                f"generator exceeded round budget ({MAX_ROUNDS}) without "
                "writing any files."
            )
        return {
            "files_written": files_written,
            "rounds_used": MAX_ROUNDS,
            "summary": f"(round budget {MAX_ROUNDS} exhausted before finish was called)",
            "scratchpad_execs": scratchpad_execs,
            "finished": False,
        }

    if require_files and not files_written:
        return "generator finished without writing any files."

    return {
        "files_written": files_written,
        "rounds_used": round_idx + 1,
        "summary": finished_summary,
        "scratchpad_execs": scratchpad_execs,
        "finished": True,
    }
