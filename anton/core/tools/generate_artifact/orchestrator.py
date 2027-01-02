"""Deterministic FSM that drives artifact generation (see design spec).

`run(state)` walks the graph nodes. Diamond nodes call
`session._llm.generate_object(...)`; the data-fetch and code-generation nodes
reuse `engine._run_loop`; verification uses `verifiers`.
"""
from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import logging
import re
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from anton.core.artifacts.bundle import multi_file_artifacts_enabled
from anton.core.artifacts.file_io import artifact_io_paths, write_artifact_text
from anton.core.artifacts.internal_files import (
    API_SPEC_FILENAME,
    PRD_FILENAME,
    TECH_SPEC_FILENAME,
)
from anton.core.artifacts import live_app_slots
from anton.core.llm.client import asked_model
from anton.core.llm.tracing import in_subpipeline
from anton.core.artifacts.store import BACKEND_LOG_FILENAME
from anton.core.backends.sandbox import BACKENDS_OFF_MESSAGE, CellSandbox, cell_sandbox_of, read_policy_of
from anton.core.utils.scratchpad import WriteGate
from anton.utils.datasources import scrub_output
from anton.utils.nofollow import read_text_nofollow, relative_parts, write_text_nofollow

from anton.core.artifacts.deck_fit import is_component_page, looks_like_deck, settle_deck_fit
from anton.core.artifacts.presentation_guidance import is_presentation_request
from anton.core.artifacts.page_checker import app_checker, page_checker_of
from anton.core.artifacts.preview_policy import preview_policy_of
from anton.core.artifacts.staging import owned_artifact_roots
from . import attachments, design, engine, observed_data, page_data, places, prompts, static_gathering, style, sub_tools, verifiers
from .discovery import checkpoint as cp
from .discovery.orchestrator import CANCELLED, run_discovery
from .discovery.notes import (  # noqa: F401  (EXEC_* re-exported: tests import them from here)
    EXEC_CODE_MAX,
    EXEC_NOTES_MAX,
    EXEC_OUTPUT_MAX,
    render_exec_notes as _render_exec_notes,
    render_web_notes as _render_web_notes,
)
from .prompts import HTML_APP_DEFAULT_PRIMARY
from .state import (
    DATA_LOOP_MAX,
    GEN_LOOP_MAX_RETRIES,
    GEN_VERIFY_MAX_RETRIES,
    NOT_ENOUGH_DATA_PREFIX,
    RUNAPP_MAX_RETRIES,
    SKIPPED_READ_ONLY_PREFIX,
    BrowserCheck,
    BrowserCheckFailed,
    FetchOutcome,
    FetchVerdict,
    GenState,
    RequiredData,
    SkippedStep,
    VerifyResult,
    known_data_usable,
    settled_artifact_type,
)

if TYPE_CHECKING:
    from anton.core.artifacts.render_check import RenderScreenshot
    from anton.utils.datasources import DatasourceCatalog

logger = logging.getLogger(__name__)


# Sentinel returned by a generation node that stopped because the turn ran
# out of budget. Distinguished from an error string on purpose: the cause is
# the forbidden retry, not unusable code, and the instruction the outer agent
# gets differs — "continue when you are ready" rather than "this failed".
OVER_BUDGET = "__over_budget__"
# The run step's live app didn't launch for a reason a new backend can't fix:
# a refused card, full slots, no slot, a setting. The files are done.
NOT_LAUNCHED = "__not_launched__"


async def _decide(state: GenState, schema, prompt_pair, node: str) -> object:
    system, user = prompt_pair
    result = await state.session._llm.generate_object(
        schema, system=system, messages=[{"role": "user", "content": user}]
    )
    value = result.model_dump() if hasattr(result, "model_dump") else result
    state.trace_log.llm_call(
        node=node, method="generate_object",
        system=system, messages=[{"role": "user", "content": user}],
        value=value, model=asked_model(state.session._llm, "planning"),
    )
    state.trace_log.verdict(node=node, schema=getattr(schema, "__name__", str(schema)), value=value)
    return result


async def _fetch_data_sample(*, state: GenState, required_text: str = "") -> FetchOutcome:
    """Run a scratchpad loop that pulls a data sample.

    Returns the notes for `data_notes`, whether the loop ran at least one
    cell that succeeded, and whether the write gate refused every cell it
    tried because the page builder only reads (`FetchOutcome`). The notes
    name each step this loop skipped, so the next steps don't take its
    source as read.
    """
    if state.public_sources is None:
        state.public_sources = _public_data_sources_skill(state.session)
    # The steps this loop adds to the run's list are the ones after this mark.
    first_skipped = len(state.skipped_steps)
    try:
        result = await engine._run_loop(
            on_text=state.peek_for("fetch_data_sample"),
            session=state.session,
            system=prompts.build_fetch_data_system_prompt(
                state.artifact_path,
                datasource_context=state.datasource_context,
                public_sources=state.public_sources,
                project_rules=state.project_rules,
                artifact_skills=state.artifact_skills,
                user_language=state.user_language,
                read_only=isinstance(getattr(state.session, "_write_gate", None), WriteGate),
                saves_page_data=settled_artifact_type(state) == "html-app",
                keeps_file=page_data.file_in_use(state),
            ),
            kickoff=prompts.build_fetch_data_kickoff(state, required_text),
            artifact_path=state.artifact_path,
            require_files=False,
            node_label="fetch_data_sample",
            trace=state.trace_log,
            spend=state.spend,
            skipped_steps=state.skipped_steps,
        )
    finally:
        state.peek_done("fetch_data_sample")
    skipped = state.skipped_steps[first_skipped:]
    if isinstance(result, str):
        # Loop failed — surface as a note so the next define / can-fetch decision sees it.
        return FetchOutcome(notes=f"(data fetch step reported: {result})", ok=False)
    if result.get("over_budget"):
        # The guard is sticky, so the caller's next `winding_down()` check is
        # what stops the pipeline. Said plainly rather than folded into a
        # summary, which would read as a fetch that completed.
        return FetchOutcome(notes="(data fetch stopped: the turn's budget ran out mid-fetch)", ok=False)
    summary = result.get("summary") or "(fetch produced no summary)"
    execs = result.get("scratchpad_execs") or []
    exec_notes = _render_exec_notes(execs)
    if exec_notes:
        summary += "\n\n" + exec_notes
    ok = any(e.get("ok", True) for e in execs)
    if not ok:
        summary += "\n\n(the fetch step ran no cell that succeeded)"
    if skipped:
        # Beside a cell that ran, the summary may still say the skipped step's source was read.
        summary += "\n\n" + "\n".join(
            "(not read: the page builder skipped this step, which would have needed the user's approval: "
            f"{phrase})"
            for phrase in _skipped_step_phrases(steps=skipped)
        )
    # `execs` holds only the cells that ran: every cell was refused when none ran and one was.
    return FetchOutcome(notes=summary, ok=ok, all_refused=bool(skipped) and not execs)


def _absorb_discovery_notes(state: GenState) -> None:
    """Render what phase A actually ran into the two channels phase E reads.

    Phase E and every cold start build their context from `data_notes` and
    `web_notes` — never from the shared message list, which is dropped at the
    spec boundary. Rendering here, from the recorded calls rather than from
    whatever the model chose to summarise, is the whole point of I-06: the
    working data-access code and the source URLs survive that boundary
    because code put them there, not because a model remembered to.

    Additive, and run exactly once per call. `scratchpad_execs` and
    `web_calls` hold only what THIS call gathered, while the notes may
    already carry an earlier call's, restored from `discovery.json` — so
    re-rendering from scratch would silently drop the restored half.
    """
    exec_notes = _render_exec_notes(state.scratchpad_execs)
    if exec_notes:
        state.data_notes = (state.data_notes + "\n\n" + exec_notes).strip()
    web_notes = _render_web_notes(state.web_calls)
    if web_notes:
        state.web_notes = (state.web_notes + "\n\n" + web_notes).strip()


def _needs_data_loop(state: GenState) -> bool:
    """Whether the emergency data loop has to run at all.

    Decided from STATE, never from what happened during this call: on a cold
    start the gathering phase ran in a different process, so any condition
    phrased as "phase A did X" is simply not computable. Both inputs are
    restored from `discovery.json`.

    Two ways in:
      1. gathering never finished — the loop ran out of rounds without
         calling `finish_gathering`, so nothing vouches for the data;
      2. a declared source has nothing executed against it.

    Condition 2 is tracked as an explicit list rather than inferred from
    whether `data_notes` is empty, and that distinction carries the whole
    correction path: a user asking for a chart over a NEW source arrives with
    notes that are far from empty — they hold the previous gathering's cells.
    Matching source names against exec text would be guesswork, so the list
    is maintained where the facts are known.

    On the normal path the list is empty by construction and the loop costs
    nothing.
    """
    if not state.gathering_complete:
        return True
    return bool(state.unverified_sources)


def _pending_required_text(state: GenState, pending: list[str]) -> str:
    """The sources define called covered while nothing vouches for them,
    each with the reason the next steps need code that reads it. Reached only
    when `known_data_usable` is false: a fullstack type, or no known data."""
    if settled_artifact_type(state) != "html-app":
        why = "the backend reads it at run time"
    else:
        why = "no executed code read it and the known data does not hold its values"
    lines = [f"- {s} — needs executed code that reads it: {why}" for s in pending]
    lines.append(
        "Run code that reads these sources even if their values appear under "
        "the known data: the next steps need working access code."
    )
    return "\n".join(lines)


def _mark_data_covered(state: GenState) -> None:
    state.unverified_sources = []
    # `finish_gathering` is the only other place that vouches for the data,
    # and a gathering that ended without it never will — so without this the
    # loop could not exit at all (I-41). The flag reaches the next
    # checkpoint, so a resumed run does not pay for this phase again.
    state.gathering_complete = True


# The last line of a data stop for an html-app, whose page embeds a
# snapshot (`_known_data_line`).
_KNOWN_DATA_STANDS_IN = (
    "Data passed in `known_data` can stand in for these reads: if the data the artifact needs is already in "
    "this chat, call generate_artifact again and pass it in `known_data`, naming the scratchpad and cell it "
    "lives in."
)
# The last line of a data stop for any other type (`_known_data_line`).
_KNOWN_DATA_CANNOT_STAND_IN = (
    "Data passed in `known_data` can't stand in for these reads: this artifact's backend reads its data at "
    "run time, so tell the user which data the page builder couldn't read."
)


def _known_data_line(*, state: GenState) -> str:
    """The last line of a data stop, chosen by the settled artifact type:
    whether data passed in `known_data` can stand in for the reads the
    builder couldn't make. Only an html-app's page embeds a snapshot; any
    other type's backend reads its source at run time (`known_data_usable`)."""
    return _KNOWN_DATA_STANDS_IN if settled_artifact_type(state) == "html-app" else _KNOWN_DATA_CANNOT_STAND_IN


def _missing_data_reason(*, state: GenState, reasoning: str, required: RequiredData | None) -> str:
    """Why the data isn't there, as the agent quotes it to the user. After a
    forced fetch it names where the fetch looked: the connections the
    required data mentions (or the first few when it mentions none), then
    where each item was expected."""
    reason = reasoning.strip()
    if not state.forced_fetch_used:
        return reason
    wheres = [it.where for it in (required.items if required else []) if it.where.strip()]
    catalog = state.datasource_catalog
    connections = list(catalog.connections) if catalog is not None else []
    # The rule the backend prompt matches declared sources to connections by.
    lowered = [w.lower() for w in wheres]
    mentioned = [c.slug for c in connections if prompts.is_declared(c, lowered)]
    looked = list(dict.fromkeys((mentioned or [c.slug for c in connections[:5]]) + wheres))
    if not looked:
        return reason
    # The agent quotes this to the user, so the reasoning ends as a sentence.
    base = reason if reason.endswith((".", "!", "?")) else reason + "."
    return f"{base} Looked in: {', '.join(looked)}."


def _not_enough_data(*, state: GenState, reasoning: str, required: RequiredData | None) -> str:
    """The "not enough data" error: why the data isn't there and where the
    fetch looked (`_missing_data_reason`), then whether `known_data` can
    stand in for it (`_known_data_line`)."""
    reason = _missing_data_reason(state=state, reasoning=reasoning, required=required)
    return f"{NOT_ENOUGH_DATA_PREFIX} {reason}\n{_known_data_line(state=state)}"


def _skipped_step_phrases(*, steps: Sequence[SkippedStep]) -> list[str]:
    """Each distinct step the page builder skipped: its own description,
    when it gave one, and what it would have changed."""
    return [
        f"{step.description} (it would {step.change})" if step.description else f"a step that would {step.change}"
        for step in dict.fromkeys(steps)
    ]


def _skipped_steps_list(*, state: GenState) -> str:
    """The run's skipped steps as a text list under `Skipped steps:`."""
    steps = "\n".join(f"- {phrase}" for phrase in _skipped_step_phrases(steps=state.skipped_steps))
    return f"Skipped steps:\n{steps}"


def _read_only_stop(*, state: GenState, reasoning: str, required: RequiredData | None) -> str:
    """The error the data loop stops with once the page builder skipped
    steps that would have needed the user's approval: why the data isn't
    there and where the fetch looked, as `_not_enough_data` says it, then
    each step it skipped, then whether `known_data` can stand in for the
    reads. Another define, can-fetch and fetch would be refused the same
    way."""
    lead = _missing_data_reason(state=state, reasoning=reasoning, required=required)
    if lead and not lead.endswith((".", "!", "?")):
        lead += "."
    return f"{SKIPPED_READ_ONLY_PREFIX} {lead}\n{_skipped_steps_list(state=state)}\n{_known_data_line(state=state)}"


def _data_stop(*, state: GenState, reasoning: str, required: RequiredData | None) -> str:
    """The error the data loop stops with: the read-only text once the
    page builder skipped a step that would have needed the user's approval,
    since that step may be why the data isn't there; else "not enough
    data"."""
    if state.skipped_steps:
        return _read_only_stop(state=state, reasoning=reasoning, required=required)
    return _not_enough_data(state=state, reasoning=reasoning, required=required)


# Unlabelled, like the specs below: the router reads each call's own prompt, as before.
async def _data_phase(state: GenState) -> str | None:
    """Run the data loop. A source marked `known_data` whose text also names a
    scratchpad goes through it to get its rows saved. When the loop cannot
    read one, the text may still hold every row: the build goes on, and the
    result names the source."""
    error = await _data_loop(state)
    pending = list(state.unverified_sources)
    if (error is None or not pending or not known_data_usable(state)
            or not set(pending) <= set(state.known_data_verified)):
        return error
    state.record("data_check", "known_data_stands_in", error)
    state.error = None
    state.unsaved_sources += [s for s in pending if s not in state.unsaved_sources]
    _mark_data_covered(state)
    return None


async def _data_loop(state: GenState) -> str | None:
    """The emergency data loop: define -> can-fetch -> fetch, bounded.

    `is_data_enough` used to stand in front of this as an LLM call. It is
    gone: the gathering phase already answered that question by calling
    `finish_gathering`, and asking a second model to re-derive the same
    verdict from a summary of the first one's work cost a call per run and
    added nothing.
    """
    if not _needs_data_loop(state):
        state.record("data_check", "skipped", "gathering already covered the data")
        return None

    # Loaded before the first decision, not on the first fetch: the decisions
    # judge what can be fetched, and the public sources are part of that.
    if state.public_sources is None:
        state.public_sources = _public_data_sources_skill(state.session)

    last_reasoning = "the gathering phase did not verify the data it declared"
    last_required: RequiredData | None = None
    fetched_ok = False
    # Unsaved before this loop; each fetch replaces what it says about its own sources.
    carried = list(state.unsaved_sources)
    while state.data_iterations < DATA_LOOP_MAX:
        if state.winding_down():
            # Not an error: whatever was fetched stays in `data_notes` and
            # `run()` stops the pipeline immediately after this phase. The
            # check belongs inside the loop because the phase can cross the
            # ceiling on its own — DATA_LOOP_MAX fetch loops plus two
            # `generate_object` calls per iteration.
            state.record(
                "data_check", "stopped_over_budget",
                f"after {state.data_iterations} iteration(s)",
            )
            return None
        state.step_started("define_required_data", attempt=state.data_iterations)
        required: RequiredData = await _decide(
            state, RequiredData, prompts.build_required_data_prompt(state),
            "define_required_data",
        )
        last_required = required
        last_reasoning = required.reasoning
        if required.items:
            required_text = "\n".join(
                f"- {it.name} — from {it.where} ({it.why})" for it in required.items
            )
            state.record("define_required_data", "done", required_text)
        else:
            # An empty list is the model's word alone. It is accepted only
            # where nothing it could skip is at stake: no declared source is
            # waiting, the rows really can sit in `known_data`, or a fetch in
            # this call already read data.
            pending = list(state.unverified_sources)
            if not pending or known_data_usable(state) or fetched_ok:
                if not fetched_ok and not page_data.known_data_holds_values(state):
                    # The known data may only say where these rows are.
                    state.unsaved_sources += [s for s in pending if s not in state.unsaved_sources]
                state.record("define_required_data", "nothing_missing", required.reasoning)
                _mark_data_covered(state)
                return None
            required_text = _pending_required_text(state, pending)
            state.record("define_required_data", "nothing_missing_rejected", ", ".join(pending))
            # Define's own reasoning says the data is there; an error built
            # from it would tell the user the opposite of what happened.
            last_reasoning = f"no executed code read {', '.join(pending)}"

        state.step_started("is_possible_to_fetch", attempt=state.data_iterations)
        can: FetchVerdict = await _decide(
            state, FetchVerdict,
            prompts.build_can_fetch_prompt(state, required_text),
            "is_possible_to_fetch",
        )
        forced = False
        if not can.possible:
            # One real attempt before giving up while a connection exists:
            # the verdict is a model's reading of a catalog that lists no
            # endpoints, and it has said "no" to data that was there. Only
            # while an iteration remains for define to judge what it found.
            if (
                state.datasource_catalog is not None
                and not state.forced_fetch_used
                and state.data_iterations + 1 < DATA_LOOP_MAX
            ):
                state.forced_fetch_used = forced = True
                state.record("is_possible_to_fetch", "no_but_trying", can.reasoning)
            else:
                state.record("is_possible_to_fetch", "no", can.reasoning)
                state.error = _data_stop(state=state, reasoning=can.reasoning, required=required)
                return state.error
        else:
            state.record("is_possible_to_fetch", "yes", can.reasoning)

        state.step_started("fetch_data_sample", attempt=state.data_iterations)
        handoff_before = static_gathering.fingerprint(state.artifact_path)
        fetched = await _fetch_data_sample(state=state, required_text=required_text)
        state.data_iterations += 1
        state.data_notes = (state.data_notes + "\n\n" + fetched.notes).strip()
        if fetched.all_refused:
            # Every cell the fetch tried would have needed the user's
            # approval, and the page builder only reads: the next fetch
            # would be refused the same way.
            state.record("fetch_data_sample", "refused_read_only", fetched.notes)
            state.error = _read_only_stop(state=state, reasoning=last_reasoning, required=last_required)
            return state.error
        if not fetched.ok:
            # The sources stay unverified; the next iteration reads the
            # failure in the notes.
            state.record("fetch_data_sample", "fail", fetched.notes)
            continue
        state.record("fetch_data_sample", "done", fetched.notes[:200])
        fetched_ok = True
        if settled_artifact_type(state) == "html-app":
            read = list(state.unverified_sources) or [it.name for it in required.items]
            if page_data.save_problem(state, handoff_before):
                state.unsaved_sources = [*(s for s in carried if s not in read), *read]
            else:
                # After a gathering that never finished, this fetch was sent for all the page needs.
                state.unsaved_sources = [s for s in carried if s not in read] if state.gathering_complete else []
        if forced:
            # The decisions said the data was not there; the next define
            # and can-fetch judge what this fetch actually found.
            continue
        # The loop fetched exactly what was declared unverified, so the list
        # clears. Not narrowed item by item: the fetch step works from
        # `define_required_data`'s consolidated list, not per source.
        _mark_data_covered(state)
        return None

    state.error = _data_stop(
        state=state,
        reasoning=f"the data loop did not converge within {DATA_LOOP_MAX} iterations. "
        f"Last assessment: {last_reasoning}",
        required=last_required,
    )
    return state.error


# Unlabelled on purpose: continuing the gathering conversation, the router detects its
# prompt as discovery (same model, warm cache); on a cold start it stays main planning.
# A writer label would move the spec every code generator follows to the cheaper model.
async def _write_tech_spec(state: GenState) -> str | None:
    state.step_started("make_tech_spec")
    if state.messages:
        # Hot path: this node is the last one that sees the gathering
        # conversation, so it continues it rather than being handed a summary.
        system = state.pipeline_system
        user = prompts.build_tech_spec_instruction(state)
        messages = state.messages
        tools = state.pipeline_tools
    else:
        # Cold start: there is no conversation. The node gets what the
        # pre-merge generator got — brief, PRD, notes, journal — assembled
        # from whatever `discovery.json` restored.
        system, user = prompts.build_tech_spec_prompt(state)
        messages = None
        tools = None
    try:
        body, trunc_err = await engine._plan_whole_document(
            state.session, system=system, user=user, node_label="make_tech_spec",
            messages=messages, tools=tools,
            trace=state.trace_log,
            on_retry=lambda: state.step_started("make_tech_spec", attempt=1),
            on_text=state.peek_for("make_tech_spec"),
        )
    finally:
        state.peek_done("make_tech_spec")
    if trunc_err is not None:
        # Deliberately terminal. Writing the cut spec would put it into
        # `_spec_context` for both generators, which would then build half a
        # system with nothing reporting the loss.
        state.record("make_tech_spec", "fail", trunc_err)
        state.error = trunc_err
        return state.error
    if not body:
        state.error = "make_tech_spec: model returned an empty specification."
        return state.error
    _write_artifact_file(state, TECH_SPEC_FILENAME, body)
    if messages is not None:
        # Into the shared history, as the PRD step's reply is: the API-spec
        # step continues this history and copies its paths from the spec.
        state.messages.extend([{"role": "user", "content": user}, {"role": "assistant", "content": body}])
    if TECH_SPEC_FILENAME not in state.internal_files:
        state.internal_files.append(TECH_SPEC_FILENAME)
    state.record("make_tech_spec", "done", "wrote spec.md")
    return None


def _write_artifact_file(state: GenState, name: str, text: str) -> None:
    write_artifact_text(state.artifact_path, name, text, getattr(state.session, "_scratchpads", None))


def _read_spec(state: GenState) -> str | None:
    """spec.md as written, or None when there is none."""
    from anton.core.artifacts.backend_launcher import read_artifact_text

    try:
        return read_artifact_text(state.artifact_path, TECH_SPEC_FILENAME, getattr(state.session, "_scratchpads", None))
    except OSError:
        return None


def _spec_context(state: GenState) -> str:
    """PRD (or the brief when there is none) + gathered data + tech spec —
    the shared context handed to api-spec and generation nodes.

    The brief is NOT sent next to a PRD. Since phase B it is the short
    proposal shown to the user, with questions and assumptions the PRD has
    already settled;
    the PRD supersedes it on every point. Measured 2026-09-16: 1 KB of every
    generation round, and a second voice the generator had to reconcile.
    """
    parts: list[str] = []
    prd = prompts.prd_section(state)
    if prd:
        parts.append(prd)
    elif state.brief.strip():
        parts.append(f"## Brief\n{state.brief.strip()}")
    if state.data_notes.strip():
        parts.append("## Data\n" + state.data_notes.strip())
    if state.web_notes.strip():
        parts.append(state.web_notes.strip())
    attached = attachments.render_for_generation(state.attachments)
    if attached:
        parts.append(attached)
    styled = style.section(state)
    if styled:
        parts.append(styled)
    spec = _read_spec(state)
    if spec is not None:
        parts.append("## Technical specification\n" + spec)
    # After spec.md: the agent's markdown may carry a `## Backend` of its own,
    # and `engine._declared_api_paths` reads the first one in this context.
    known = prompts.known_data_section(state)
    if known:
        parts.append(known)
    journal = state.journal()
    if journal:
        parts.append("## Progress journal (steps completed so far)\n" + journal)
    return "\n\n".join(parts)


# Unlabelled, like the tech spec.
async def _make_api_spec(state: GenState) -> str | None:
    state.step_started("make_api_spec")
    stateless = state.artifact_type == "fullstack-stateless-app"
    # Same split as `_write_tech_spec`: continue the shared history when there
    # is one, fall back to the assembled context on a cold start.
    try:
        spec_or_err = await engine._generate_api_spec(
            state.session, _spec_context(state), stateless=stateless,
            trace=state.trace_log, node_label="make_api_spec",
            messages=state.messages or None,
            tools=state.pipeline_tools if state.messages else None,
            system_override=state.pipeline_system if state.messages else None,
            project_rules=state.project_rules,
            on_retry=lambda: state.step_started("make_api_spec", attempt=1),
            on_text=state.peek_for("make_api_spec"),
        )
    finally:
        state.peek_done("make_api_spec")
    if spec_or_err.startswith("Error:"):
        state.error = f"make_api_spec: {spec_or_err}"
        return state.error
    state.api_spec = spec_or_err
    _write_artifact_file(state, API_SPEC_FILENAME, spec_or_err)
    if API_SPEC_FILENAME not in state.internal_files:
        state.internal_files.append(API_SPEC_FILENAME)
    state.record("make_api_spec", "done", "wrote openapi.json")
    return None


def _cell_sandbox(state: GenState) -> CellSandbox | None:
    """The sandbox policy the session's scratchpads run agent code under, or None."""
    return cell_sandbox_of(getattr(state.session, "_scratchpads", None))


def _runs_live_apps(state: GenState) -> bool:
    """Whether a fullstack app runs in an app slot: a sandboxed deployment
    with live apps on. Sandboxed without them, fullstack is refused. The
    setting is read first, so with live apps off nothing new is looked up."""
    return live_app_slots.live_apps_enabled() and _cell_sandbox(state) is not None


# What the agent does instead where nothing starts an app backend.
_BUILD_AN_HTML_APP = (
    "Build it as an html-app instead: register one with `create_artifact` and "
    "call `generate_artifact` on its slug."
)


def _fullstack_refusal(state: GenState) -> str | None:
    """Why no fullstack app can run here, or None. Sandboxed without live
    apps, the sandbox starts no backend, and the refusal says to build an
    html-app. With them, a launch that can never succeed (no host records it,
    a setting is broken) refuses here too, before the pipeline spends anything."""
    if _cell_sandbox(state) is None:
        return None
    if not live_app_slots.live_apps_enabled():
        return f"{BACKENDS_OFF_MESSAGE} {_BUILD_AN_HTML_APP}"
    blocker = live_app_slots.live_app_launch_blocker(state.session)
    return str(blocker) if blocker is not None else None


def _verify_datasource_env(state: GenState) -> dict[str, str]:
    """The `DS_*` the import check gets: the connections backend.py reads.

    The connections are declared into metadata only after this check passes,
    so they are mapped from the source here, the way `_declare_datasources`
    will map them, and resolved the way the launch resolves them.
    """
    from anton.core.artifacts.backend_launcher import build_datasource_env

    try:
        source = (state.artifact_path / "backend.py").read_text(encoding="utf-8")
    except OSError:
        return {}
    refs, _ = _map_datasources(state.session, verifiers._ds_keys(source))
    return build_datasource_env(
        getattr(state.session, "_data_vault", None), refs, slug=state.slug
    )


def _vault(session):
    """The session's vault, or a local one. Mirrors handle_update_artifact."""
    from anton.core.datasources.data_vault import LocalDataVault

    return getattr(session, "_data_vault", None) or LocalDataVault()


def _list_connections(vault) -> list[dict]:
    """`list_connections()` as a list, or [] when this is not a real vault.

    A returned coroutine is closed explicitly: in tests the session is an
    `AsyncMock` whose `_data_vault` is truthy while `list_connections()` yields a
    coroutine. Swallowing the TypeError is not enough — an abandoned coroutine
    surfaces as a RuntimeWarning at GC time, outside any `catch_warnings` block.
    """
    try:
        raw = vault.list_connections()
    except Exception:  # noqa: BLE001
        return []
    if inspect.iscoroutine(raw):
        raw.close()
        return []
    try:
        return [c for c in raw if isinstance(c, dict)]
    except TypeError:
        return []


def _datasource_catalog(session) -> DatasourceCatalog | None:
    """The session's connections as a `DatasourceCatalog` (DS_* names, no
    values), or None when there are none."""
    try:
        vault = _vault(session)
        if not _list_connections(vault):
            return None
        from anton.utils.datasources import collect_datasource_catalog

        # Same notes as the chat prompt: the backend generator writes its own
        # API calls, so it hits the same API traps.
        notes = getattr(session, "_connector_usage_notes", None)
        return collect_datasource_catalog(vault, usage_notes=notes)
    except Exception:  # noqa: BLE001
        return None


_PUBLIC_SOURCES_SKILL = "public-data-sources"


def _public_data_sources_skill(session) -> str:
    """Body of the built-in public-data-sources skill, or "".

    The catalog must not be copied into the prompt — it already lives in
    `builtin_skills/public-data-sources/SKILL.md` and is maintained there. The
    sub-generator has no `recall_skill`, so the body is fed in directly from the
    same `SkillStore` the main agent uses, through `load_for_artifacts`: a
    same-named skill replaces the built-in only from a folder an artifact
    build trusts, never one linked in from another person.

    In tests the session is an `AsyncMock`, and `store.load_for_artifacts(...)`
    returns a **coroutine**. Type-checking `declarative_md` alone is not enough: an
    abandoned coroutine surfaces as a RuntimeWarning at GC time, in the output of
    an arbitrary test rather than the one that created it. So it is closed
    explicitly — the same treatment as in `_list_connections`. (In `_pads_dict` no
    coroutine appears at all, because the mock is rejected by type before any
    call; here the call is unavoidable.)
    """
    if getattr(session, "_internet_research_enabled", True) is False:
        # A catalog of internet endpoints the session must not use.
        return ""
    try:
        store = getattr(session, "_skill_store", None)
        skill = store.load_for_artifacts(_PUBLIC_SOURCES_SKILL) if store is not None else None
        if inspect.iscoroutine(skill):
            skill.close()
            return ""
        body = getattr(skill, "declarative_md", None)
        return body if isinstance(body, str) else ""
    except Exception:  # noqa: BLE001
        return ""


def _project_rules(session) -> str:
    """The workspace's anton.md as the `Project rules` section, or "".

    Read with `read_anton_md_user_text` (no template boilerplate), not
    `build_anton_md_context`: that one frames
    the file for the main agent ("Project Context") and records the read for
    `anton_md_modified_since_last_read`. In tests the session is an
    `AsyncMock`, whose call returns a coroutine, closed here as in
    `_public_data_sources_skill`. A session without a workspace (the bench,
    some tests) has no project rules.
    """
    read = getattr(getattr(session, "_workspace", None), "read_anton_md_user_text", None)
    if read is None:
        return ""
    try:
        text = read()
    except OSError as exc:
        # A workspace that refuses links raises when anton.md is one.
        logger.warning(
            "generate_artifact: anton.md unreadable, building without project rules: %s",
            type(exc).__name__,
        )
        return ""
    if inspect.iscoroutine(text):
        text.close()
        return ""
    return prompts.project_rules_section(text) if isinstance(text, str) else ""


def _artifact_skills(session) -> str:
    """The `Artifact skills` section: every skill the host trusts for
    artifact builds (`SkillStore.list_for_artifacts`), or "".

    `public-data-sources` is left out: the fetch step already gets its body
    whole (`_public_data_sources_skill`). A test-double store returns a
    coroutine, closed as there.
    """
    store = getattr(session, "_skill_store", None)
    list_for_artifacts = getattr(store, "list_for_artifacts", None)
    if list_for_artifacts is None:
        return ""
    skills = list_for_artifacts()
    if inspect.iscoroutine(skills):
        skills.close()
        return ""
    if not isinstance(skills, list):
        return ""
    return prompts.artifact_skills_section(
        [s for s in skills if s.label != _PUBLIC_SOURCES_SKILL]
    )


def _known_connection_hints(session) -> list[str]:
    """`<slug> → DS_<PREFIX>__<FIELD>` for every connection. Never raises.

    Hands over the ready env prefix, not just the slug: turning `<engine>-<name>`
    into `DS_<ENGINE>_<NAME>` sanitises special characters (`prod-db.eu` →
    `PROD_DB_EU`, see `_slug_env_prefix`). Asking the model to derive it itself
    means asking it to repeat exactly the normalisation it already got wrong —
    otherwise it would not have reached this error.
    """
    try:
        from anton.core.artifacts.models import DatasourceRef

        hints = []
        for c in _list_connections(_vault(session)):
            if not (c.get("engine") and c.get("name")):
                continue
            ref = DatasourceRef(engine=c["engine"], name=c["name"])
            hints.append(f"{ref.slug} → {ref.env_prefix}__<FIELD>")
        return sorted(hints)
    except Exception:  # noqa: BLE001
        return []


def _map_datasources(session, ds_keys: list[str]) -> tuple[list, list[str]]:
    """Map DS_* env keys used by backend.py to vault `DatasourceRef`s.

    Returns `(refs, unmapped)`. A key maps when some connection's
    `DS_<ENGINE>_<NAME>` prefix matches `DS_..._<FIELD>`, to the longest such
    prefix: postgres/prod--db builds DS_POSTGRES_PROD__DB, which also starts
    with postgres/prod's DS_POSTGRES_PROD__. Mirrors the vault
    lookup already used by `handle_update_artifact` (tool_handlers.py): the
    session attribute is `_data_vault`, falling back to `LocalDataVault()`.
    """
    from anton.core.artifacts.models import DatasourceRef
    from anton.core.datasources.data_vault import _slug_env_prefix

    # Through `_list_connections`, like the two neighbours: a vault that
    # raises here — after the backend has been written and verified — used to
    # escape as "generator crashed" and throw both loops' work away (I-47).
    # With no connections every key is unmapped, and the loop is told so.
    conns = [
        (c["engine"], c["name"])
        for c in _list_connections(_vault(session))
        if c.get("engine") and c.get("name")
    ]
    refs: list = []
    unmapped: list[str] = []
    for key in ds_keys:
        match = max(
            ((e, n) for (e, n) in conns if key.startswith(_slug_env_prefix(e, n) + "__")),
            key=lambda conn: len(_slug_env_prefix(*conn)),
            default=None,
        )
        if match is None:
            unmapped.append(key)
        else:
            ref = DatasourceRef(engine=match[0], name=match[1])
            if ref.slug not in {r.slug for r in refs}:
                refs.append(ref)
    return refs, unmapped


async def _declare_datasources(state: GenState, refs: list) -> None:
    """Persist the mapped `DatasourceRef`s into artifact metadata.

    An empty list is written too, not skipped: it is the verified backend's
    answer for THIS iteration, and a backend rewritten to read no database
    must not keep the previous run's connection in `metadata.datasources`,
    where `launch_backend` would go on handing it those credentials.
    `store.update(datasources=[])` is the
    documented way to clear the list.
    """
    from anton.core.tools.tool_handlers import resolve_artifact_store

    store = resolve_artifact_store(state.session)
    if store is not None:
        store.update(state.slug, datasources=list(refs))
        state.record(
            "declare_datasources", "done",
            ", ".join(r.slug for r in refs) if refs else "none declared; list cleared",
        )


def _absorb_files_written(state: GenState, result: dict) -> None:
    for f in result["files_written"]:
        if f not in state.files_written:
            state.files_written.append(f)


def _verification_feedback(verdict: VerifyResult) -> str:
    """The verifier's findings as the next attempt's kickoff context."""
    return (
        "\n\n## Verification failed — fix these\n"
        + "\n".join(f"- {e}" for e in verdict.errors)
        + ("\nWarnings:\n" + "\n".join(f"- {w}" for w in verdict.warnings) if verdict.warnings else "")
    )


def _kickoff_with_screenshot(
    state: GenState, *, text: str, screenshot: "RenderScreenshot | None"
) -> "str | list[dict]":
    """The next attempt's kickoff: `text`, followed by the screenshot of the
    page the previous attempt wrote when the render check failed it, so the
    generator sees what the findings in `text` describe.

    Text alone when there is no such screenshot, or when the model refused
    a render screenshot earlier in the session: another would cost a
    refused request. A refusal of this one is handled where it is sent
    (`engine._run_loop`).
    """
    from anton.core.artifacts import render_check
    from anton.core.tools.tool_handlers import render_screenshots_refused

    if screenshot is None or render_screenshots_refused(state.session):
        return text
    page = f"{state.slug}/{state.browser_page}"
    return [{"type": "text", "text": text}, *render_check.screenshot_blocks(screenshot, page=page)]


def _terminal_error(
    side: str, *, verify_failures: int, verdict: VerifyResult | None, last_loop_error: str | None,
) -> str:
    """Name the cause that actually exhausted its budget.

    "verification failed" only when the verifier's own retry budget ran out.
    The old single wording claimed a verification retry that, on the
    loop-failure path, never happened.
    """
    if verify_failures > GEN_VERIFY_MAX_RETRIES and verdict is not None:
        return (
            f"{side.capitalize()} verification failed after {verify_failures} attempt(s): "
            + "; ".join(verdict.errors)
        )
    return f"{side.capitalize()} generation failed: " + (
        last_loop_error or f"generation did not produce a verifiable {side}"
    )


@in_subpipeline("artifact_writer")
async def _gen_verify_backend(state: GenState, extra_context: str = "") -> str | None:
    stateless = state.artifact_type == "fullstack-stateless-app"
    system = prompts.build_backend_system_prompt(
        state.artifact_path,
        stateless=stateless,
        datasources=state.datasource_catalog,
        declared_sources=state.declared_sources,
        data_notes=state.data_notes,
        user_language=state.user_language,
        live_app=_runs_live_apps(state),
        project_rules=state.project_rules,
        artifact_skills=state.artifact_skills,
    )
    verdict = None  # guards the terminal message when no attempt ever verified
    last_loop_error: str | None = None  # see the comment in _gen_verify_frontend
    loop_failures = 0  # separate budgets — see _gen_verify_frontend
    verify_failures = 0
    extra = ("\n\n" + extra_context) if extra_context else ""
    for attempt in range(GEN_LOOP_MAX_RETRIES + GEN_VERIFY_MAX_RETRIES + 1):
        state.step_started("generate_backend", attempt=attempt)
        kickoff = prompts.build_backend_kickoff(_spec_context(state), state.api_spec or "{}") + extra
        if stateless:
            injections = [(
                "backend.py",
                "backend.py written. Now write requirements.txt listing EVERY "
                "package imported in backend.py (one per line). Then call finish.",
            )]
        else:
            injections = [
                (
                    "backend.py",
                    "backend.py written. Now write state_manifest.json — the flat "
                    "key-schema object from the DURABLE STATE rules, with every "
                    "Collection name the code uses listed in `collections`.",
                ),
                (
                    "state_manifest.json",
                    "state_manifest.json written. Now write requirements.txt "
                    "listing EVERY package imported in backend.py (one per line, "
                    "but NEVER `anton_state` — it is injected at runtime). Then "
                    "call finish.",
                ),
            ]
        try:
            result = await engine._run_loop(
                session=state.session, system=system, kickoff=kickoff,
                artifact_path=state.artifact_path,
                node_label="generate_backend", attempt=attempt, trace=state.trace_log,
                step_injections=injections, spend=state.spend,
                on_text=state.peek_for("generate_backend"), skipped_steps=state.skipped_steps,
            )
        finally:
            state.peek_done("generate_backend")
        if isinstance(result, dict) and result.get("over_budget"):
            state.record("generate_backend", "stopped_over_budget",
                         "the write loop did not close in its wind-down rounds")
            return OVER_BUDGET
        if isinstance(result, str):
            state.record("generate_backend", "error", result)
            last_loop_error = result
            loop_failures += 1
            if loop_failures > GEN_LOOP_MAX_RETRIES:
                break
            extra = f"\n\n## Previous attempt failed\n{result}\nFix it and try again."
            continue
        _absorb_files_written(state, result)
        state.record("generate_backend", "done", result.get("summary", ""))

        state.step_started("verify_backend", attempt=attempt)
        verdict, ds_keys = await verifiers.verify_backend(
            scratchpad_pool=state.session._scratchpads,
            slug=state.slug, artifact_path=state.artifact_path,
            artifact_type=state.artifact_type,
            api_operations=verifiers.contract_operations(state.api_spec),
            # Sandbox or not, the import sees only the connections backend.py
            # reads, as `_launch_datasource_env` gives the launch.
            ds_env=_verify_datasource_env(state),
            # A live app's slot installs nothing, so nothing is installed here either.
            **({"live_app": True} if _runs_live_apps(state) else {}),
        )
        state.trace_log.verifier(
            node="verify_backend", ok=verdict.ok,
            errors=list(verdict.errors), warnings=list(verdict.warnings),
        )
        if verdict.ok:
            # Spec: DS_* keys with no matching vault connection are errors.
            refs, unmapped = _map_datasources(state.session, ds_keys)
            if unmapped:
                known = _known_connection_hints(state.session)
                msg = (
                    "backend reads DS_* env keys with no matching vault "
                    "connection: " + ", ".join(unmapped)
                    + ". Available connections and their env-var namespaces: "
                    + ("; ".join(known) or "(none)")
                    + ". Use one of those namespaces verbatim."
                )
                state.record("verify_backend", "fail", msg)
                verdict.errors.append(msg)
                verify_failures += 1
                if verify_failures > GEN_VERIFY_MAX_RETRIES:
                    break
                extra = _verification_feedback(verdict)
                continue
            state.record("verify_backend", "ok", "; ".join(verdict.warnings))
            state.verify_warnings.extend(f"backend: {w}" for w in verdict.warnings)
            await _declare_datasources(state, refs)
            return None
        state.record("verify_backend", "fail", "; ".join(verdict.errors))
        verify_failures += 1
        if verify_failures > GEN_VERIFY_MAX_RETRIES:
            break
        extra = _verification_feedback(verdict)
    state.error = _terminal_error(
        "backend", verify_failures=verify_failures, verdict=verdict,
        last_loop_error=last_loop_error,
    )
    return state.error


def _frontend_entry(state: GenState, written: list[str]) -> Path | None:
    """The entry file this attempt produced, or None when it wrote none.

    Both branches pick ONLY among what this attempt actually wrote. The
    expected name (`static/index.html`, or `primary`) is the expectation,
    `written` is the fact, and the fact is what must be verified: a file of
    the expected name left over from a previous generation would otherwise
    pass the verifier on behalf of an attempt that never wrote it (I-43 for
    the fullstack branch; the html-app branch had the same hole first).
    """
    if state.is_fullstack:
        target = prompts.FULLSTACK_FRONTEND_TARGET
        if not any(Path(rel).as_posix() == target for rel in written):
            return None
        entry = state.artifact_path / target
        return entry if entry.is_file() else None
    # html-app: with no primary set, candidate #1 becomes the default
    # `index.html`, and a leftover file of that name would shadow the fresh
    # `report.html`. Within what was written, primary takes priority — for the
    # case where the loop wrote several .html.
    written_html = [rel for rel in written if rel.endswith(".html")]
    target = state.primary or HTML_APP_DEFAULT_PRIMARY
    for rel in [r for r in written_html if r == target] + written_html:
        p = state.artifact_path / rel
        if p.is_file():
            return p
    return None


def _read_frontend_html(state: GenState, written: list[str]) -> str | None:
    entry = _frontend_entry(state, written)
    return entry.read_text(encoding="utf-8") if entry is not None else None


def _adopt_entry_as_primary(state: GenState, entry_file: Path) -> None:
    """Point the artifact's primary at the page its build wrote and checked
    (an html-app's page, or a full-stack app's static/index.html).

    The model may have named the file differently — bring metadata in line
    with the fact, or the renderer opens the wrong file. Only for the page
    the run ends with: if a later attempt still runs, its cleanup deletes
    this file and a primary written now would dangle. The name is the one
    just checked, not re-guessed from the list: with `partials.html`
    written before `index.html`, the first `.html` is a file no verifier
    opened (I-45).
    """
    actual = entry_file.relative_to(state.artifact_path).as_posix()
    if actual != (state.primary or HTML_APP_DEFAULT_PRIMARY):
        from anton.core.tools.tool_handlers import resolve_artifact_store

        store = resolve_artifact_store(state.session)
        if store is not None:
            store.update(state.slug, primary=actual)
        state.primary = actual


class _AttemptCheck(NamedTuple):
    """An attempt's own browser check and the page it loaded."""

    check: BrowserCheck
    entry: Path


@in_subpipeline("artifact_writer")
async def _gen_verify_frontend(
    state: GenState, extra_context: str = ""
) -> "str | BrowserCheckFailed | None":
    """Generate and verify the page. `extra_context` rides on the first
    kickoff — the browser findings from `_run_and_verify_app` when the
    served fullstack page failed to load cleanly (S-02).

    An html-app whose last build passed the static checks and failed its
    browser check ends with `BrowserCheckFailed`: that build's page stays
    on disk, and the agent repairs it. Every other failure ends with the
    terminal error string."""
    design.choose(state, _read_spec(state))
    look = design.system_section(state)
    if state.is_fullstack:
        system = prompts.build_frontend_system_prompt(
            state.artifact_path,
            live_app=_runs_live_apps(state),
            user_language=state.user_language,
            project_rules=state.project_rules,
            artifact_skills=state.artifact_skills,
            recalled_preferences=state.recalled_preferences,
            stated_preferences=state.user_preferences,
            design=look,
            policy=preview_policy_of(state.session),
        )
    else:
        system = prompts.build_subagent_system_prompt(
            state.artifact_path,
            primary=state.primary,
            user_language=state.user_language,
            project_rules=state.project_rules,
            artifact_skills=state.artifact_skills,
            recalled_preferences=state.recalled_preferences,
            stated_preferences=state.user_preferences,
            presentation=is_presentation_request(state.user_request, state.agent_understanding),
            design=look,
            policy=preview_policy_of(state.session),
        )
    verdict = None  # guards the terminal message when no attempt ever verified
    # The loop's failure reason (round budget, no tool calls) is kept separately:
    # it cannot ride on VerifyResult — a variable argument breaks the contract
    # lock's AST walk (test_no_unresolvable_rule_literals).
    last_loop_error: str | None = None
    # Separate budgets: a loop failure must not consume the retry reserved for
    # fixing verifier findings (and vice versa). The range bound is the sum —
    # each iteration spends exactly one of the two budgets, and the inner
    # checks break as soon as either is exhausted.
    loop_failures = 0
    verify_failures = 0
    extra = ("\n\n" + extra_context) if extra_context else ""
    page = page_data.PageData()
    if not state.is_fullstack:
        # Before the first attempt, which overwrites the page whose data an edit keeps.
        existing = state.artifact_path / (state.primary or HTML_APP_DEFAULT_PRIMARY)
        page = page_data.collect(state, page_data.existing_page(state, existing))
    data_section, must_be_read = page_data.section(page), page.must_be_read
    # The render check's screenshot of the page the previous attempt wrote,
    # when the check failed that page: the next kickoff shows it beside the
    # findings in `extra`. Only from the attempt just before.
    failed_shot: "RenderScreenshot | None" = None
    # The `.html` files the previous attempt reported writing. Known on the
    # verify-failure path only: a loop failure returns a message, not a result.
    stale_html: list[str] = []
    # This attempt's own browser check and the page it loaded, when the
    # attempt got that far. Reset every attempt: `state.browser_*` keep an
    # earlier attempt's values, which can name a page this attempt deleted.
    last_check: _AttemptCheck | None = None
    for attempt in range(GEN_LOOP_MAX_RETRIES + GEN_VERIFY_MAX_RETRIES + 1):
        state.step_started("generate_frontend", attempt=attempt)
        last_check = None
        if attempt > 0:
            # With append, a retry would extend the truncated remains of the
            # previous attempt. Delete deterministically: the "first chunk is
            # always mode=\"w\"" rule is in the prompt, but cannot be relied on.
            # Only for attempt > 0: before the first attempt the file may well be
            # a working previous version of the artifact.
            #
            # Both the expected name AND what the failed attempt actually wrote
            # go: with no `primary` set, an attempt that wrote `report.html`
            # left it behind while a non-existent `index.html` was "deleted",
            # and the next attempt's `mode="a"` extended the remains (I-44).
            expected = (
                prompts.FULLSTACK_FRONTEND_TARGET
                if state.is_fullstack
                else (state.primary or HTML_APP_DEFAULT_PRIMARY)
            )
            for rel in dict.fromkeys([expected, *stale_html]):
                (state.artifact_path / rel).unlink(missing_ok=True)
                if rel in state.files_written:
                    state.files_written.remove(rel)
            stale_html = []
        if state.is_fullstack:
            kickoff = prompts.build_frontend_kickoff(_spec_context(state), state.api_spec or "{}") + extra
        else:
            context = "\n\n".join(part for part in (_spec_context(state), data_section) if part)
            kickoff = _kickoff_with_screenshot(
                state, text=prompts.build_user_kickoff(context) + extra, screenshot=failed_shot,
            )
            # The site whose look the page follows, when the call named one (ENG-5524).
            kickoff = style.with_kickoff_image(state, kickoff)
        failed_shot = None
        try:
            result = await engine._run_loop(
                session=state.session, system=system, kickoff=kickoff,
                artifact_path=state.artifact_path,
                node_label="generate_frontend", attempt=attempt, trace=state.trace_log,
                spend=state.spend,
                on_text=state.peek_for("generate_frontend"), skipped_steps=state.skipped_steps,
            )
        finally:
            state.peek_done("generate_frontend")
        if isinstance(result, dict) and result.get("over_budget"):
            state.record("generate_frontend", "stopped_over_budget",
                         "the write loop did not close in its wind-down rounds")
            return OVER_BUDGET
        if isinstance(result, str):
            state.record("generate_frontend", "error", result)
            last_loop_error = result
            loop_failures += 1
            if loop_failures > GEN_LOOP_MAX_RETRIES:
                break
            extra = f"\n\n## Previous attempt failed\n{result}\nFix it and try again."
            continue
        _absorb_files_written(state, result)
        stale_html = [f for f in result["files_written"] if f.endswith(".html")]
        state.record("generate_frontend", "done", result.get("summary", ""))

        state.step_started("verify_frontend", attempt=attempt)
        entry_file = _frontend_entry(state, result["files_written"])
        unbound = ""
        if entry_file is not None and page.data:
            unbound = await asyncio.to_thread(_bind_page_data, state, entry_file, page)
        if entry_file is not None and not state.is_fullstack:
            # Off the event loop, like the browser check below: the page and
            # each asset can be megabytes, and every conversation in the
            # process waits on this loop.
            await asyncio.to_thread(_embed_attachments, state, entry_file)
        if entry_file is None:
            # One channel: this message rides on VerifyResult like every other
            # check — otherwise the contract lock cannot see it and the terminal
            # error loses its cause (verdict used to stay None).
            verdict = VerifyResult(errors=[
                "No HTML entry file was written. Write static/index.html "
                "(or the html-app page)."
            ])
        elif unbound:
            verdict = VerifyResult(errors=[f"The host could not put the data into the page: {unbound}"])
        else:
            # In a thread: the static checks scan the whole page, which an
            # embedded asset can grow to tens of megabytes.
            from anton.core.artifacts.geography_pages import generated_requirement

            if not state.is_fullstack:
                await asyncio.to_thread(_fit_deck, state, entry_file)
            html = entry_file.read_text(encoding="utf-8")
            deck = not state.is_fullstack and is_presentation_request(state.user_request, state.agent_understanding)
            verdict = await asyncio.to_thread(
                verifiers.verify_frontend, html, is_fullstack=state.is_fullstack,
                api_paths=verifiers.contract_paths(
                    verifiers.contract_operations(state.api_spec)
                ) if state.is_fullstack else None,
                live_app=state.is_fullstack and _runs_live_apps(state),
                presentation=deck,
                geography=generated_requirement(state, entry_file),
                policy=preview_policy_of(state.session),
            )
            # A deck may quote a few figures in its text and read no rows.
            if must_be_read and not deck:
                read = await asyncio.to_thread(
                    verifiers.verify_reads_page_data, html, retry=verify_failures < GEN_VERIFY_MAX_RETRIES,
                )
                verdict.errors.extend(read.errors)
                verdict.warnings.extend(read.warnings)
            if verdict.ok and not state.is_fullstack:
                # Second gate, only once the text checks pass and only for the
                # single-file page — see `verify_frontend_live` for why not the
                # fullstack frontend. In a thread: the browser subprocess or
                # the render-check request blocks for seconds.
                from anton.core.tools.tool_handlers import render_screenshots_refused

                policy = _cell_sandbox(state)
                page_checker = page_checker_of(state.session)
                if page_checker.can_load(sandboxed=policy is not None):
                    state.step_started("browser_check", attempt=attempt)
                live = await asyncio.to_thread(
                    verifiers.verify_frontend_live, entry_file, cell_sandbox=policy,
                    read_policy=read_policy_of(getattr(state.session, "_scratchpads", None)),
                    screenshot=not render_screenshots_refused(state.session),
                    previous_html=state.previous_page[1] if state.previous_page is not None else None,
                    policy=preview_policy_of(state.session), page_checker=page_checker,
                )
                state.browser_status = live.status
                state.comparison = live.comparison
                state.browser_findings_listed = live.findings_listed
                state.browser_screenshot = live.screenshot
                state.browser_coverage = live.coverage
                state.browser_page = entry_file.relative_to(state.artifact_path).as_posix()
                last_check = _AttemptCheck(check=live, entry=entry_file)
                if live.status == "failed":
                    failed_shot = live.screenshot
                if live.status == "unverified":
                    state.trace_log.node("verify_frontend", "browser_skipped", live.reason)
                    _note_skipped(state, f"browser load of the page: {live.reason}")
                else:
                    # `extend`, not `append`: the contract lock keys on
                    # `.append(...)` / `VerifyResult(...)` literals, and these
                    # strings are registered where `verify_frontend_live`
                    # builds them.
                    verdict.errors.extend(live.verdict.errors)
                    verdict.warnings.extend(live.verdict.warnings)
            # The fullstack page is loaded later, from its running backend
            # (`_run_and_verify_app`): under file:// its `/api/*` fetches
            # cannot resolve.
        state.trace_log.verifier(
            node="verify_frontend", ok=verdict.ok,
            errors=list(verdict.errors), warnings=list(verdict.warnings),
        )
        if verdict.ok:
            # A full-stack app's too: one registered as a page keeps the
            # page's "index.html", which names nothing beside static/.
            _adopt_entry_as_primary(state, entry_file)
            page_data.drop_unread_files(state, page, html)
            state.record("verify_frontend", "ok", "; ".join(verdict.warnings))
            state.verify_warnings.extend(f"frontend: {w}" for w in verdict.warnings)
            # Compared with the site it should look like, and repaired once
            # through the editor when it clearly differs (ENG-5524).
            await style.check_and_repair(state)
            return None
        state.record("verify_frontend", "fail", "; ".join(verdict.errors))
        verify_failures += 1
        if verify_failures > GEN_VERIFY_MAX_RETRIES:
            break
        extra = _verification_feedback(verdict)
    state.error = _terminal_error(
        "frontend", verify_failures=verify_failures, verdict=verdict,
        last_loop_error=last_loop_error,
    )
    if verify_failures > GEN_VERIFY_MAX_RETRIES and last_check is not None and last_check.check.status == "failed":
        # The last build passed the static checks, since the browser check
        # runs only then, and failed in a browser. Its page is the one left
        # on disk: the agent repairs that page against these findings.
        live, entry_file = last_check
        _adopt_entry_as_primary(state, entry_file)
        return BrowserCheckFailed(
            page=entry_file.relative_to(state.artifact_path).as_posix(),
            findings=tuple(live.verdict.errors),
            views=live.views,
            screenshot=live.screenshot,
            error=state.error,
            comparison=live.comparison,
            warnings=page_data.data_warnings([*state.verify_warnings, *verdict.warnings]),
        )
    return state.error


# ---------------------------------------------------------------------------
# run_app / verify_fullstack + run() assembly
# ---------------------------------------------------------------------------


async def _launch_backend(**kwargs):
    """Indirection so tests can monkeypatch the real launcher."""
    from anton.core.artifacts.backend_launcher import launch_artifact_backend

    return await launch_artifact_backend(**kwargs)


def _safe_get_paths(api_spec: str | None) -> list[str]:
    """GET paths from openapi.json with no `{param}` and no required params."""
    if not api_spec:
        return []
    try:
        spec = json.loads(api_spec)
    except json.JSONDecodeError:
        return []
    out: list[str] = []
    for path, ops in (spec.get("paths") or {}).items():
        if "{" in path:
            continue
        get = (ops or {}).get("get")
        if not isinstance(get, dict):
            continue
        params = get.get("parameters") or []
        if any(p.get("required") for p in params if isinstance(p, dict)):
            continue
        out.append(path)
    return out


async def _probe_app(state: GenState, port: int) -> str | None:
    """Health check + safe GET routes. Returns an error string or None."""
    base = f"http://127.0.0.1:{port}"

    def _get(url: str) -> tuple[int, str]:
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                return resp.status, resp.read(4096).decode(errors="replace")
        except urllib.error.HTTPError as e:
            return e.code, ""
        except Exception as e:  # noqa: BLE001
            return 0, str(e)

    status, _ = await asyncio.to_thread(_get, base + "/api/health")
    if status != 200:
        return _probe_problem(status, [])
    # The routes are independent, so they are probed at once: the wait is the
    # slowest route's latency, not the sum. Reported in spec order.
    paths = _safe_get_paths(state.api_spec)
    results = await asyncio.gather(*(asyncio.to_thread(_get, base + p) for p in paths))
    return _probe_problem(
        status, [live_app_slots.ProbeResult(path=path, status=code) for path, (code, _) in zip(paths, results)],
    )


def _probe_problem(health: int, routes: Sequence[live_app_slots.ProbeResult]) -> str | None:
    """What a probe found wrong, or None: `/api/health` answers 200, and no
    safe GET route goes unanswered (0) or answers 5xx. Routes in spec order."""
    if health != 200:
        return f"health check GET /api/health returned {health} (expected 200)."
    for route in routes:
        if route.status == 0 or route.status >= 500:
            return f"endpoint GET {route.path} failed with status {route.status}."
    return None


async def _tail_log(state: GenState, limit: int = 2000) -> str:
    from anton.core.artifacts.backend_launcher import LOG_TAIL_WINDOW, read_artifact_text

    pool = getattr(state.session, "_scratchpads", None)

    def _read() -> str:
        # Under a read policy the log is read as the sandbox would, so a link
        # agent code planted at it can't bring a denied file into the tail.
        try:
            text = read_artifact_text(
                state.artifact_path, BACKEND_LOG_FILENAME, pool, errors="replace",
                tail_bytes=max(LOG_TAIL_WINDOW, 4 * limit),
            )
        except OSError:
            return ""
        # Scrubbed before the cut, so a cut between a key and its token cannot strip the
        # key.
        return scrub_output(text)[-limit:] if text else ""

    # Keep the file read and redaction off the event loop.
    return await asyncio.to_thread(_read)


def _launch_datasource_env(state: GenState) -> dict[str, str]:
    """The `DS_*` set this artifact's backend is entitled to.

    The pipeline launches the backend itself and never passes through
    `handle_launch_backend`, so without this the generator's own launch would
    be the one path that still hands the subprocess every credential in the
    process — the same artifact would be more exposed when the generator
    started it than when the agent did.

    Readable by here: `_declare_datasources` writes the list into metadata
    during backend generation, which finishes before this node runs. A session
    with no vault, or an artifact that declared nothing, yields `{}` — and `{}`
    is passed rather than None on purpose, so an artifact that needs no
    datasource gets the inherited `DS_*` stripped instead of inheriting them.
    """
    from anton.core.artifacts.backend_launcher import build_datasource_env
    from anton.core.tools.tool_handlers import resolve_artifact_store

    store = resolve_artifact_store(state.session)
    if store is None:
        return {}
    try:
        artifact = store.open(state.slug)
    except Exception:  # noqa: BLE001 — a metadata read must not fail the launch
        return {}
    if artifact is None:
        return {}
    # `_data_vault` and not the module's `_vault()` helper: this must resolve
    # exactly the way `handle_launch_backend` does, or the two launch paths
    # drift again through a different door.
    return build_datasource_env(
        getattr(state.session, "_data_vault", None),
        getattr(artifact, "datasources", None),
        slug=state.slug,
    )


@in_subpipeline("artifact_writer")
async def _run_and_verify_app(state: GenState) -> "str | object | None":
    if _runs_live_apps(state):
        return await _run_and_verify_app_in_slot(state)
    # `_tracked_backends` is initialised on ChatSession (session.py), but use the
    # same defensive getattr-or-create as handle_launch_backend for parity with
    # non-standard session objects.
    tracked = getattr(state.session, "_tracked_backends", None)
    if not isinstance(tracked, dict):
        tracked = {}
        state.session._tracked_backends = tracked
    problem = ""
    for attempt in range(RUNAPP_MAX_RETRIES + 1):
        state.step_started("run_app", attempt=attempt)
        # Rebuilt on every attempt, not once before the loop: the retry below
        # regenerates `backend.py`, and `_gen_verify_backend` writes the
        # datasources the new code reads into metadata via
        # `_declare_datasources`. An env built before that has no `DS_*` for a
        # namespace the rewrite introduced, and the relaunch fails on the
        # first query with correct code (I-42).
        ds_env = _launch_datasource_env(state)
        launch = await _launch_backend(
            slug=state.slug,
            artifact_folder=state.artifact_path,
            scratchpad_pool=state.session._scratchpads,
            tracked_backends=tracked,
            ds_env=ds_env,
            health_path="/api/health",
        )
        if isinstance(launch, str):  # launcher error (install / readiness)
            state.record("run_app", "fail", launch)
            problem = launch
        else:
            port = launch["port"]
            state.app_port = port
            state.app_url = launch.get("url") or f"http://127.0.0.1:{port}"
            from anton.core.artifacts.backend_launcher import app_backends_reachable
            from anton.core.tools.tool_handlers import resolve_artifact_store

            reachable = app_backends_reachable(state.session)
            store = resolve_artifact_store(state.session)
            # A pod-local port in metadata makes org-mode cowork-server refuse the preview.
            if store is not None and reachable:
                store.update(state.slug, port=port)
            state.record("run_app", "done", f"port {port}" if reachable else "started in the pod")
            state.step_started("verify_fullstack", attempt=attempt)
            probe_err = await _probe_app(state, port)
            if probe_err is None:
                # The backend answers; now the page itself, served by it.
                live_err = await _verify_app_in_browser(state)
                if live_err is OVER_BUDGET:
                    return OVER_BUDGET
                if live_err is not None:
                    state.error = live_err
                    return live_err
                state.record("verify_fullstack", "ok", f"port {port}" if reachable else "in the pod")
                return None
            state.record("verify_fullstack", "fail", probe_err)
            problem = probe_err

        if attempt >= RUNAPP_MAX_RETRIES:
            break
        stop = await _regenerate_backend_after(state, problem)
        if stop is not None:
            return stop

    state.error = (
        f"Application failed to launch: {problem}\n\n"
        f"--- backend.log tail ---\n{await _tail_log(state)}"
    )
    return state.error


async def _regenerate_backend_after(
    state: GenState, problem: str, *, tail: str | None = None,
) -> "str | object | None":
    """One backend-loop retry with the failure + log tail passed as kickoff
    context (NOT persisted into data_notes, so later steps stay clean).
    None when the launch should be tried again; otherwise what the run
    returns: the regeneration's error, or `OVER_BUDGET`.

    `tail` is the log tail the failure came with, as a live app's launch
    hands it over; without one, backend.log's. A tail the problem already
    quotes, or an empty one, isn't added again."""
    if tail is None:
        extra_context = f"## Previous launch failure\n{problem}\n\n## backend.log tail\n{await _tail_log(state)}"
    else:
        extra_context = f"## Previous launch failure\n{problem}" + _tail_section(problem, tail, heading="## backend.log tail")
    regen_err = await _gen_verify_backend(state, extra_context=extra_context)
    if regen_err is OVER_BUDGET:
        # Propagated as the sentinel, never as an error string: assigning
        # it to `state.error` would surface "__over_budget__" to the user
        # as a failed generation AND forbid the repeat call, when the
        # files are on disk and a continuation is exactly what is wanted.
        return OVER_BUDGET
    if regen_err is not None:
        state.error = regen_err
        return regen_err
    return None


def _tail_section(problem: str, tail: str, *, heading: str) -> str:
    """`tail` under `heading`, to follow `problem`; empty when the problem
    already quotes the log tail or there is none."""
    if not tail or "\nLog tail:\n" in problem:
        return ""
    return f"\n\n{heading}\n{tail}"


# Launch failures a rewritten backend can fix. Every other one (a refused
# card, no slot answering, a setting) ends the run with its own sentence.
_RETRYABLE_LIVE_APP_FAILURES = frozenset({"app_not_ready", "missing_package"})


async def _run_and_verify_app_in_slot(state: GenState) -> "str | object | None":
    """`_run_and_verify_app` for a live app. The backend runs in an app slot,
    never in this process; the probe goes through the slot; and no browser
    loads the page, since the app's address opens only in its owner's
    browser. `NOT_LAUNCHED` when the launch didn't happen for a reason a new
    backend can't fix (`state.launch_failure` holds it). A run that gives up
    stops the app it launched, so it doesn't hold a slot, unless the person
    refused the card for its relaunch, which leaves it running."""
    from anton.core.tools.tool_handlers import resolve_artifact_store

    problem, tail = "", ""
    launched = False
    # The check the latest launched app failed, for a later failure to name.
    failed_check = ""
    for attempt in range(RUNAPP_MAX_RETRIES + 1):
        state.step_started("run_app", attempt=attempt)
        # Read on every attempt: a regenerated backend declares its
        # connections into metadata again (see `_run_and_verify_app`).
        store = resolve_artifact_store(state.session)
        artifact = store.open(state.slug) if store is not None else None
        # Only paths the slot's probe takes, which refuses the whole probe
        # for one it doesn't; health first, each path once, as many as one
        # probe takes.
        routes = _safe_get_paths(state.api_spec)
        refused = [path for path in routes if not live_app_slots.probe_path_accepted(path)]
        if refused:
            _note_skipped(state, f"probe of {', '.join(refused)}: an app slot probes only plain paths")
        paths = list(dict.fromkeys(
            ["/api/health", *(path for path in routes if path not in refused)]
        ))[:live_app_slots.MAX_PROBE_PATHS]
        try:
            launch = await live_app_slots.launch_live_app(
                state.session, slug=state.slug, folder=state.artifact_path,
                datasources=getattr(artifact, "datasources", None) or (),
                probe_paths=paths,
            )
        except live_app_slots.LiveAppLaunchError as exc:
            state.record("run_app", "fail", str(exc))
            if exc.cause not in _RETRYABLE_LIVE_APP_FAILURES:
                state.launch_failure = await _after_earlier_launch(state, exc, failed_check) if launched else exc
                return NOT_LAUNCHED
            problem, tail = str(exc), exc.log_tail
        else:
            launched = True
            state.app_url = launch.address
            state.live_app = launch
            state.record("run_app", "done", f"slot {launch.slot}")
            state.step_started("verify_fullstack", attempt=attempt)
            if launch.probe_error:
                # The slot, not the app: a new backend can't fix it.
                problem, tail = f"the app slot couldn't probe the app: {launch.probe_error}.", launch.log_tail
                state.record("verify_fullstack", "fail", problem)
                break
            answered = {result.path: result.status for result in launch.probe}
            probe_err = _probe_problem(
                answered.get("/api/health", 0),
                [live_app_slots.ProbeResult(path=path, status=answered.get(path, 0)) for path in paths[1:]],
            )
            if probe_err is None:
                _note_skipped(
                    state,
                    f"browser load of {prompts.FULLSTACK_FRONTEND_TARGET}: a live app opens only in "
                    "its owner's browser, at its own address",
                )
                state.browser_status = "unverified"
                state.record("verify_fullstack", "ok", f"slot {launch.slot}, API probe only")
                return None
            state.record("verify_fullstack", "fail", probe_err)
            problem, tail = probe_err, launch.log_tail
            failed_check = probe_err

        if attempt >= RUNAPP_MAX_RETRIES:
            break
        stop = await _regenerate_backend_after(state, problem, tail=tail)
        if stop is not None:
            if launched:
                await _stop_launched_app(state)
                if stop is not OVER_BUDGET:
                    state.error = stop = _with_stop_note(state, stop)
            return stop

    if launched:
        await _stop_launched_app(state)
    state.error = _with_stop_note(state, f"Application failed to launch: {problem}" + _tail_section(
        problem, tail, heading="--- backend.log tail ---",
    ))
    return state.error


async def _stop_launched_app(state: GenState) -> None:
    """Gave up on an app that may still run: free its slot, and send no
    address for it. When the stop fails, `state.live_app_stop_note` says
    where the app may still run, for the run's final text."""
    slot = await live_app_slots.stop_live_app(state.session, folder=state.artifact_path)
    state.app_url, state.live_app = None, None
    if slot is not None:
        state.live_app_stop_note = (
            f"The app may still be running in slot {slot}: the run could not stop it. "
            "It stops by itself after a while with no requests."
        )


def _with_stop_note(state: GenState, text: str) -> str:
    """`text`, then where an app the run could not stop may still run."""
    return f"{text}\n\n{state.live_app_stop_note}" if state.live_app_stop_note else text


async def _after_earlier_launch(
    state: GenState, failure: live_app_slots.LiveAppLaunchError, failed_check: str,
) -> live_app_slots.LiveAppLaunchError:
    """`failure` for a run whose earlier attempt launched an app that then
    failed `failed_check`. A refused card promised to leave that app
    running, so it stays and the sentence says where it runs; after any
    other failure the run gives up on it and stops it. Either way the result
    sends no address that reads as a working app's."""
    if failure.cause == "launch_not_approved":
        state.app_url, state.live_app = None, None
        address = await live_app_slots.running_app_address(state.session, folder=state.artifact_path)
        earlier = (
            f"The app this run launched earlier still runs at `{address}`, but it failed its check: {failed_check}"
            if address is not None
            else f"The app this run launched earlier failed its check: {failed_check}"
        )
    else:
        await _stop_launched_app(state)
        earlier = (
            f"The app this run launched earlier failed its check: {failed_check} {state.live_app_stop_note}"
            if state.live_app_stop_note
            else f"The app this run launched earlier failed its check, so the run stopped it: {failed_check}"
        )
    return live_app_slots.LiveAppLaunchError(f"{failure} {earlier}", cause=failure.cause, log_tail=failure.log_tail)


async def _verify_app_in_browser(state: GenState) -> "str | None | object":
    """Load the served fullstack page in a headless browser (S-02).

    `verify_frontend_live` cannot see this page: under file:// its `/api/*`
    fetches fail for the harness's reasons. Served by the backend `run_app`
    just launched, every finding is the page's own — a console error, a
    missing asset in `static/` (an HTTP 404 from the origin), a `fetch()` to
    a route the backend does not serve.

    Findings go back to the FRONTEND generator, once, as kickoff context;
    the backend keeps running and serves the rewritten file from disk, so
    the second load needs no relaunch. No browser → the skip is noted for
    the result (S-03) and the step rests on the probe. Returns None when the
    page is clean or unchecked, an error string when it stays broken, or
    `OVER_BUDGET` propagated from the regeneration.
    """
    from anton.core.artifacts import render_check

    target = prompts.FULLSTACK_FRONTEND_TARGET
    policy = _cell_sandbox(state)
    browser_policy = read_policy_of(getattr(state.session, "_scratchpads", None)) or policy
    page_checker = page_checker_of(state.session)
    for attempt in range(RUNAPP_MAX_RETRIES + 1):
        live = await asyncio.to_thread(
            verifiers.verify_app_live, state.app_url, cell_sandbox=browser_policy, page_checker=page_checker,
        )
        if live is None:
            reason = app_checker(page_checker).skip_reason(sandboxed=policy is not None)
            state.trace_log.node("verify_fullstack", "browser_skipped", reason)
            _note_skipped(state, f"browser load of {target} via the running backend: {reason}")
            state.browser_status = "unverified"
            state.browser_coverage = None
            return None
        state.browser_status = "passed" if live.ok else "failed"
        # The local browser presses nothing: it saw the page as it opens.
        state.browser_coverage = render_check.view_coverage()
        state.trace_log.verifier(
            node="verify_fullstack", ok=live.ok,
            errors=list(live.errors), warnings=list(live.warnings),
        )
        if live.ok:
            state.verify_warnings.extend(f"frontend (served): {w}" for w in live.warnings)
            return None
        state.record("verify_fullstack", "fail", "; ".join(live.errors))
        if attempt >= RUNAPP_MAX_RETRIES:
            break
        regen_err = await _gen_verify_frontend(
            state,
            extra_context=(
                "## Loaded in a browser from the running backend — fix these\n"
                + "\n".join(f"- {e}" for e in live.errors)
            ),
        )
        if regen_err is OVER_BUDGET:
            return OVER_BUDGET
        if regen_err is not None:
            return regen_err
    return (
        f"The page served at {state.app_url} does not load cleanly: "
        + "; ".join(live.errors)
    )


def _stage_attachments(state: GenState) -> None:
    """Copy the user's asset files into the artifact before generation (S-01).

    Here and not in the discovery phase: the destination depends on the
    artifact type (`static/` for fullstack), which `write_prd` settles, and
    a cancelled run must not leave copies behind. Deterministic on purpose —
    the generators are told the relative names and never touch the bytes.
    The copies are artifact files, so they join `files_written`. An asset
    that staging skips goes into the result's `warnings`, so the user hears
    that their file is not on the page.
    """
    if not state.attachments:
        return
    written = attachments.stage_assets(
        state.attachments,
        state.artifact_path,
        static=bool(state.is_fullstack),
        owned_roots=owned_artifact_roots(state.session),
        policy=read_policy_of(getattr(state.session, "_scratchpads", None)),
        into_assets=multi_file_artifacts_enabled(state.session),
    )
    for rel in written:
        if rel not in state.files_written:
            state.files_written.append(rel)
    skipped = [f"{a.name}: {a.skipped}" for a in state.attachments if a.skipped]
    state.verify_warnings.extend(f"attached file not on the page: {s}" for s in skipped)
    if written or skipped:
        state.record(
            "stage_attachments", "done" if written else "skipped",
            "; ".join([*written, *skipped]),
        )


def _bind_page_data(state: GenState, entry_file: Path, page: page_data.PageData) -> str:
    """Put the gathered data into the html-app page the generator wrote, before
    its checks, or take it out of a page that goes without it
    (`PageData.bound_in`). Written the way `_embed_attachments` writes, for
    the same reasons. Returns why the data is not in the page, or "": unlike
    an asset, a page without its data is not worth checking."""
    policy = read_policy_of(getattr(state.session, "_scratchpads", None))
    as_files = multi_file_artifacts_enabled(state.session)
    try:
        root, folder = artifact_io_paths(state.artifact_path, policy)
        target = folder.joinpath(*relative_parts(state.artifact_path, entry_file))
        html = observed_data.strip_binding(read_text_nofollow(root, target))
        if not re.search(r"<(?:html|head)\b", html, re.IGNORECASE):
            # Both tags are optional in HTML, and `bind` needs one of them.
            html = re.sub(r"\A\s*(?:<!doctype[^>]*>)?", r"\g<0><head></head>", html, flags=re.IGNORECASE)
        data = page.bound_in(html)
        found = places.index(data) if data and places.needed(html) else None
        bound = observed_data.bind(html, data, found, as_files=as_files)
        with state.page_lock:
            if state.abandoned.is_set():
                return ""
            # The data files first: the page that includes them lands after.
            for rel, text in (observed_data.data_file_texts(data) if data and as_files else {}).items():
                done = sub_tools.write_file(state.artifact_path, rel, text, policy=policy)
                if not done.get("ok"):
                    return done["message"]
                if done["written"] not in state.files_written:
                    state.files_written.append(done["written"])
            write_text_nofollow(root, target, bound)
    except (OSError, ValueError) as exc:
        return str(exc)
    return ""


def _embed_attachments(state: GenState, entry_file: Path) -> None:
    """Put each staged asset the html-app page references into the page as a
    `data:` URI (`attachments.embed_assets`), before the page is verified:
    the app preview shows only the page itself, never a file next to it.
    The fullstack frontend keeps its references: its backend serves
    `static/`. The page is read and rewritten refusing a link below the
    artifact folder, since agent code can write there. A page that cannot be
    rewritten keeps its references, which the checks then report.

    With multi-file artifacts on (ENG-5509) the assets sit in `assets/` and
    the page links them: nothing is embedded."""
    staged = [*state.attachments, *state.style_assets, *state.brand_assets]
    if not staged or multi_file_artifacts_enabled(state.session):
        return
    try:
        policy = read_policy_of(getattr(state.session, "_scratchpads", None))
        root, folder = artifact_io_paths(state.artifact_path, policy)
        entry_file = folder.joinpath(*relative_parts(state.artifact_path, entry_file))
        html = read_text_nofollow(root, entry_file)
        embedded = attachments.embed_assets(
            html, staged, state.artifact_path,
            cell_sandbox=policy,
        )
        if embedded != html:
            # The thread this runs in outlives a cancelled run: once the
            # handler gave the run up and put the page back, write nothing.
            with state.page_lock:
                if state.abandoned.is_set():
                    return
                write_text_nofollow(root, entry_file, embedded)
    except (OSError, ValueError):
        state.trace_log.node("verify_frontend", "embed_skipped", "the page could not be rewritten")


def _fit_deck(state: GenState, entry_file: Path) -> None:
    """Give a deck's page the host's fit script (ENG-5521), before its checks.

    A deck by the request, or by the page (an existing deck rebuilt from a
    request that did not say "slides"). The model's own scale-and-centre
    code kept running the slide off the window; the script owns that now.
    Written the way `_embed_attachments` writes, for the same reasons."""
    try:
        policy = read_policy_of(getattr(state.session, "_scratchpads", None))
        root, folder = artifact_io_paths(state.artifact_path, policy)
        target = folder.joinpath(*relative_parts(state.artifact_path, entry_file))
        html = read_text_nofollow(root, target)
        deck = not is_component_page(html) and (
            is_presentation_request(state.user_request, state.agent_understanding) or looks_like_deck(html))
        fitted = settle_deck_fit(html, deck)
        if fitted != html:
            with state.page_lock:
                if state.abandoned.is_set():
                    return
                write_text_nofollow(root, target, fitted)
    except (OSError, ValueError):
        state.trace_log.node("verify_frontend", "deck_fit_skipped", "the page could not be rewritten")


def _note_skipped(state: GenState, text: str) -> None:
    """Record a check that did not run, once per distinct reason.

    A retry re-enters the same branch; the user needs to hear that the
    browser never loaded the page, not how many attempts skipped it.
    """
    if text not in state.checks_skipped:
        state.checks_skipped.append(text)


def _skipped_steps_warning(*, state: GenState, built: bool) -> str:
    """The warning that names the steps the page builder skipped because
    they would have needed the user's approval. Only a result that `built`
    a page says the page uses the data the builder could read."""
    skipped = "; ".join(_skipped_step_phrases(steps=state.skipped_steps))
    uses = " The page uses the data it could read." if built else ""
    return (
        "The page builder only reads data, so it skipped these steps, which would have needed the user's "
        f"approval: {skipped}.{uses} Don't run these steps yourself unless the user asked for them."
    )


def _result_warnings(*, state: GenState, built: bool) -> list[str]:
    """The result's warnings: the checks' own, then, when the page builder
    skipped steps that would have needed the user's approval, one line that
    names them (`_skipped_steps_warning`). The line goes on the result only;
    the state keeps its own list."""
    if not state.skipped_steps:
        return state.verify_warnings
    return [*state.verify_warnings, _skipped_steps_warning(state=state, built=built)]


def with_skipped_steps(
    *, state: GenState, result: "dict | str | BrowserCheckFailed",
) -> "dict | str | BrowserCheckFailed":
    """The run's outcome as the tool handler gets it, naming the steps the
    page builder skipped on every ending: a failure's text ends with the
    list, unless it is the data loop's read-only stop, which already lists
    them (`SKIPPED_READ_ONLY_PREFIX`); a page left for a browser repair, or
    a result with no warnings of its own (`cancelled`,
    `needs_confirmation`), carries the warning (`_skipped_steps_warning`).
    A result built on `_result_shell` already carries it."""
    if not state.skipped_steps:
        return result
    if isinstance(result, str):
        if result.startswith(SKIPPED_READ_ONLY_PREFIX):
            return result
        return f"{result}\n{_skipped_steps_list(state=state)}"
    warning = _skipped_steps_warning(state=state, built=False)
    if isinstance(result, BrowserCheckFailed):
        return dataclasses.replace(result, warnings=(*result.warnings, warning))
    if "warnings" not in result:
        return {**result, "warnings": [warning]}
    return result


# Outcomes where a step went wrong; only their detail goes back to the agent, for the repair.
_STEP_FAILURES = frozenset({
    "fail", "failed", "error", "no", "nothing_missing_rejected", "refused_read_only",
    "stopped_over_budget", "truncated", "unconfirmed",
})


def _result_shell(state: GenState, *, built: bool = False) -> dict:
    """The fields a generated, not-launched or budget-stopped result
    carries. `built` is true only for a result that built a page
    (`_finish`)."""
    from anton.core.artifacts.backend_launcher import app_backends_reachable

    shell = {
        "files_written": state.files_written,
        # Generation input, not output: it physically sits in the artifact folder
        # but is not an artifact for the user (see the design spec, 3.6).
        "internal_files": state.internal_files,
        # Always present, empty lists included: the agent's instruction
        # branches on them, and an absent key reads as "nothing to say"
        # only if the agent knows the key exists (S-03).
        "warnings": _result_warnings(state=state, built=built),
        "checks_skipped": state.checks_skipped,
        # True only when a browser loaded the page and found nothing wrong.
        # The handler picks the agent's instruction by it.
        "verified_in_browser": state.browser_status == "passed",
        "summary": "; ".join(f"{s.node}:{s.outcome}" for s in state.trace),
        "trace": [
            {
                "node": s.node,
                "outcome": s.outcome,
                **(
                    {"detail": s.detail}
                    if s.detail and s.outcome in _STEP_FAILURES
                    else {}
                ),
            }
            for s in state.trace
        ],
    }
    # Beside a pass: the views the check measured and the tabs and toggles it
    # did not press. The agent's instruction lets it call only the views
    # `browser_checked` names verified or working.
    if state.browser_status == "passed" and state.browser_coverage is not None:
        shell["browser_checked"] = state.browser_coverage.checked
        shell["browser_unchecked"] = state.browser_coverage.unchecked
    # What the build broke, blanked or removed against the page as the turn
    # found it. The handler's instruction has the agent name each one.
    from anton.core.artifacts.render_check import comparison_notes

    changes = comparison_notes(state.comparison)
    if changes.found:
        shell["changes_from_previous"] = changes._asdict()
    # Seen live: the agent presented `<path>/static/index.html` as the
    # entry point of a fullstack app: the
    # port was in the trace, the URL nowhere, and the system prompt's "prefer
    # the url the launch step returned" had nothing to prefer.
    if state.app_url and app_backends_reachable(state.session):
        shell["url"] = state.app_url
        if state.app_port is not None:
            shell["port"] = state.app_port
    # A live app: its address in the sentence the agent relays, and the
    # declared connections it didn't get. Never a port.
    if state.live_app is not None:
        shell["live_app"] = state.live_app.message()
    # The model itself, not its JSON: the handler takes it out of the result
    # and shows it to the agent as an image beside the text, captioned with
    # the page the check loaded.
    if state.browser_screenshot is not None:
        shell["screenshot"] = state.browser_screenshot
        shell["screenshot_page"] = state.browser_page
    return shell


def _save_checkpoint(state: GenState, stage: str) -> None:
    """Write `discovery.json` at a stage transition.

    Every field phase E reads goes in, because the boundary has to survive
    the process: `data_notes` and `web_notes` live only in memory otherwise,
    and the pad-inspection step that used to rebuild them on a cold start is
    gone.
    """
    cp.save(
        state.artifact_path,
        cp.DiscoveryCheckpoint(
            request_fingerprint=cp.request_fingerprint(state.user_request),
            call_fingerprint=cp.call_fingerprint(
                state.agent_understanding, state.known_data, state.user_preferences,
                state.user_language,
            ),
            pipeline_stage=stage,
            artifact_type=state.final_artifact_type or state.artifact_type,
            gathering_complete=state.gathering_complete,
            declared_sources=list(state.declared_sources),
            unverified_sources=list(state.unverified_sources),
            brief_markdown=state.brief,
            data_notes=state.data_notes,
            web_notes=state.web_notes,
            assumptions=list(state.assumptions),
            open_points=list(state.open_points),
            attachments=[a.to_dict() for a in state.attachments],
            known_data=state.known_data,
            known_data_verified=list(state.known_data_verified),
            skipped_steps=[step.model_dump() for step in state.skipped_steps],
            data_handoff=page_data.handoff_id(state),
            data_handoff_known_data=(
                cp.fingerprint(state.known_data) if page_data.saved_now(state) else state.saved_known_data
            ),
            unsaved_sources=list(state.unsaved_sources),
        ),
        policy=read_policy_of(getattr(state.session, "_scratchpads", None)),
    )


def _invalidate_specs(state: GenState) -> None:
    """Drop specs written for a previous PRD.

    Runs after phase C succeeds, on EVERY new `prd.md` — not only when the
    request changed. The most common correction keeps the same request and
    only fixes the brief, and a spec built from the un-corrected requirements
    is exactly what a later cold start would pick up.

    Deliberately not run before phase A: a cancelled or early-failing run
    must not destroy the previous, working state (same principle as
    invariant 9 for the entry file).
    """
    for name in (TECH_SPEC_FILENAME, API_SPEC_FILENAME):
        path = state.artifact_path / name
        if path.is_file():
            path.unlink()
        if name in state.internal_files:
            state.internal_files.remove(name)
    state.api_spec = None


def _brief_fields(state: GenState) -> dict:
    """What the calling agent needs to know about the brief on success.

    Acting first, the user either saw the brief (`brief_shown`) or its text
    travels here for the agent to relay. Asking first, the user confirmed it.
    """
    if state.brief_shown:
        return {"brief_shown": True}
    if state.act_first and state.brief:
        return {"brief_summary": state.brief}
    return {}


def _mark_presentation(state: GenState) -> None:
    """Record in metadata whether this build was a slide deck.

    The same test that gave the build the deck rules and the deck check, so
    the flag names what was built. Written on every successful build, so a
    deck later rebuilt as something else loses it.
    """
    from anton.core.tools.tool_handlers import resolve_artifact_store

    deck = not state.is_fullstack and is_presentation_request(
        state.user_request, state.agent_understanding
    )
    store = resolve_artifact_store(state.session)
    if store is None:
        return
    current = store.read_metadata(state.slug)
    if current is not None and current.presentation != deck:
        store.update(state.slug, presentation=deck)


def _finish(state: GenState) -> dict:
    _mark_presentation(state)
    design.mark(state)
    _save_checkpoint(state, cp.STAGE_GENERATED)
    return {"status": "generated", **_result_shell(state, built=True), **_brief_fields(state)}


def _not_launched(state: GenState) -> dict:
    """The files are built and passed their checks, but the live app didn't
    launch: `cause` and `detail` say why, and `launch_backend` starts it
    once that's settled."""
    _save_checkpoint(state, cp.STAGE_GENERATED)
    failure = state.launch_failure
    return {
        "status": "not_launched",
        "cause": failure.cause,
        "detail": str(failure),
        **_result_shell(state),
        **_brief_fields(state),
    }


def _cancelled(state: GenState) -> dict:
    """Nothing written, nothing deleted.

    The folder may already hold a previous run's work; cancelling means "do
    not rebuild", not "erase what is there".
    """
    return {
        "status": "cancelled",
        "reason": "user declined the brief",
        "qa_log": state.qa_log_markdown(),
    }


def _needs_confirmation(state: GenState) -> dict:
    return {
        "status": "needs_confirmation",
        "brief_summary": state.brief,
        "prd_path": str(state.artifact_path / PRD_FILENAME),
        "artifact_type": state.final_artifact_type or state.artifact_type,
        "qa_log": state.qa_log_markdown(),
    }


def _stopped_over_budget(state: GenState, detail: str) -> dict:
    # `brief_summary` travels with every budget stop the user has not seen
    # the brief for: the run can end before any brief was shown, and then
    # this is the only way to show them one.
    return {
        "status": "stopped_over_budget",
        "detail": _with_stop_note(state, detail),
        **({"brief_shown": True} if state.brief_shown else {"brief_summary": state.brief}),
        **_result_shell(state),
    }


async def run(state: GenState, *, entry: str = cp.ENTRY_FULL) -> "dict | str | BrowserCheckFailed":
    """Walk the whole pipeline from wherever this call is entitled to start.
    Meanwhile the check after each cell leaves this artifact's live app
    alone: the run step is the run's only launch, and a cell in one write
    loop could otherwise relaunch the other loop's half-written files."""
    building = getattr(state.session, "_live_apps_building", None)
    if not isinstance(building, set):
        return await _run(state, entry=entry)
    building.add(state.slug)
    try:
        return await _run(state, entry=entry)
    finally:
        building.discard(state.slug)


async def _run(state: GenState, *, entry: str) -> "dict | str | BrowserCheckFailed":
    state.entry = entry
    # Before the spec step, which writes the chosen style into spec.md (ENG-5738).
    design.settle(state)
    if state.is_fullstack and (refusal := _fullstack_refusal(state)) is not None:
        # A fullstack artifact is done only once its backend runs: refuse
        # before any question or brief when nothing here can run it. With
        # live apps on, the backend runs in an app slot instead.
        state.error = refusal
        return state.error
    if state.act_first and entry not in (cp.ENTRY_FULL, cp.ENTRY_NEW_ITERATION):
        # A repeat call past the brief: an earlier turn showed it (for
        # `ENTRY_CONFIRM`, the budget stop that asked to continue).
        state.brief_shown = True
    if entry in (cp.ENTRY_FULL, cp.ENTRY_CONFIRM, cp.ENTRY_NEW_ITERATION):
        stage = await run_discovery(state, entry=entry)
        if stage == CANCELLED:
            return _cancelled(state)
        # Before either checkpoint save below: the notes ARE part of the
        # boundary being persisted, and a run that stops for confirmation has
        # already paid for the gathering they record.
        _absorb_discovery_notes(state)
        if stage == cp.STAGE_AWAITING_CONFIRMATION:
            _save_checkpoint(state, cp.STAGE_AWAITING_CONFIRMATION)
            # Same stage on disk, two different things to tell the user.
            # "Show the brief and get agreement" and "we stopped because this
            # got expensive — continue?" are not the same question, and the
            # second has to mention the budget or the user never learns why
            # the work stopped short.
            if state.winding_down():
                result = _stopped_over_budget(
                    state, "budget reached at the brief"
                )
            else:
                result = _needs_confirmation(state)
            if state.unanswered_question:
                result["unanswered_question"] = state.unanswered_question
            return result
        _invalidate_specs(state)
        _save_checkpoint(state, cp.STAGE_PRD_WRITTEN)

    if state.is_fullstack and (refusal := _fullstack_refusal(state)) is not None:
        # The gathering step settled on a fullstack type: refuse before the
        # spec and generation spend anything.
        state.error = refusal
        return state.error

    if entry != cp.ENTRY_GENERATE:
        # Before the spec phase, not only before generation: `make_tech_spec`
        # is the single most expensive call in the pipeline (it carries the
        # whole shared history), and by here `prd.md` plus a `PRD_WRITTEN`
        # checkpoint are already on disk, so stopping is cheap to resume.
        if state.winding_down():
            return _stopped_over_budget(
                state, "budget reached before the specification"
            )
        err = await _data_phase(state)
        if err is not None:
            return err
        # Re-checked AFTER the data phase, not only before it: that phase is
        # itself unbounded enough to cross the ceiling, and the node right
        # below is the most expensive call in the pipeline.
        if state.winding_down():
            return _stopped_over_budget(
                state, "budget reached while gathering the missing data"
            )
        err = await _write_tech_spec(state)
        if err is not None:
            return err
        if state.is_fullstack:
            err = await _make_api_spec(state)
            if err is not None:
                return err
        _save_checkpoint(state, cp.STAGE_SPEC_WRITTEN)
        # The shared history has done its job: `spec.md` is the recoding
        # point now. Dropping it here, in one place, is what keeps the
        # generation rounds as small as they are today.
        state.messages = []

    if state.winding_down():
        return _stopped_over_budget(
            state, "budget reached before file generation started"
        )

    _stage_attachments(state)
    style.stage(state)
    design.stage_logo(state)

    if not state.is_fullstack:
        err = await _gen_verify_frontend(state)
        if err is OVER_BUDGET:
            return _stopped_over_budget(state, "the page could not be closed in time")
        if err is not None:
            return err
        return _finish(state)

    back_err, front_err = await asyncio.gather(
        _gen_verify_backend(state), _gen_verify_frontend(state)
    )
    # `gather` waits for both: cancelling the second mid-call would leave a
    # half-written file, which is strictly worse than one extra round.
    if OVER_BUDGET in (back_err, front_err):
        return _stopped_over_budget(
            state, "a write loop could not be closed in time"
        )
    if back_err is not None:
        return back_err
    if front_err is not None:
        return front_err
    # Over the ceiling the backend is not launched at all — no process
    # started, no port written into metadata. Both loops closed, so the files
    # are there; what is missing is only the launch, and that is what the
    # continuation does.
    if state.winding_down():
        return _stopped_over_budget(
            state, "budget reached before launching the backend"
        )
    err = await _run_and_verify_app(state)
    if err is OVER_BUDGET:
        return _stopped_over_budget(state, "the backend could not be rebuilt in time")
    if err is NOT_LAUNCHED:
        return _not_launched(state)
    if err is not None:
        return err
    return _finish(state)
