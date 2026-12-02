"""Phase A of the artifact pipeline: a bounded ReAct loop that determines
the artifact type, gathers/verifies data, and asks clarifying questions.

Shape mirrors generate_artifact/engine.py's `_run_loop` — same tool-call
protocol (Anthropic-style tool_use / tool_result blocks), same round budget
idea — but with a different, smaller tool set and a control tool
(`finish_gathering`) instead of `finish`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from anton.core.utils.scratchpad import CELL_NOT_RUN_REASONS, scratchpad_action

from .. import sub_tools as protocol
from ..state import known_data_usable
from . import prompts, sub_tools
from .notes import known_data_sources, render_gathering_notes, source_key, string_list
from .state import PrdState, gathering_question_budget

if TYPE_CHECKING:
    from anton.chat_session import ChatSession


# Same order of magnitude as generate_artifact's MAX_ROUNDS=20: the loop also
# spends rounds on scratchpad/web_search/web_fetch calls, not just on
# ask_user, so a much smaller cap would cut off legitimate data-gathering.
MAX_ROUNDS = 20


def _web_tools() -> dict[str, tuple]:
    """`name -> (handler, input field recorded in `web_calls`)` for the two web
    sub-tools. Both forward to the main agent's fallback handlers."""
    from anton.core.tools.web_tools import (
        handle_web_fetch_fallback,
        handle_web_search_fallback,
    )

    return {
        "web_search": (handle_web_search_fallback, "query"),
        "web_fetch": (handle_web_fetch_fallback, "url"),
    }


# Why completion waits after a step in the same response that the page
# builder's read-only rule refused: the model reads that result first, then
# finishes from what it has. It never says the step needs to succeed, since
# it won't run if sent again.
_REFUSED_IN_BATCH = (
    "a step in this response did not run because the page builder only reads data, and it won't run if "
    "sent again. Read its result, then call finish_gathering on its own with the data already gathered or "
    "available from the chat, or name the data you couldn't get."
)


def _exec_ran(outcome) -> bool:
    """Whether a scratchpad exec result describes a cell that executed.

    False for an `ok=True` result whose cell never ran (the single-scratchpad
    guard's challenge, a change the user didn't approve, a step the page
    builder's read-only rule refused), hence the `reason`,
    and for a cell the runtime reported as failed: none is working
    data-access code.
    """
    if getattr(outcome, "reason", "") in CELL_NOT_RUN_REASONS:
        return False
    return getattr(outcome, "ok", None) is not False


def _complete_gathering(state, inp):
    claimed_type = str(inp.get("artifact_type") or "")
    # The schema's `enum` (see sub_tools.FINISH_GATHERING_SCHEMA)
    # is a hint, not an enforced constraint — a model can still
    # emit a type outside the enum. Left unchecked, that string
    # reaches `write_prd`'s `ArtifactStore.update(type=...)`
    # unvalidated until much later, where it raises ValueError
    # and crashes the whole run instead of just falling back to
    # the type that was already known-good. The check is against
    # what this pipeline BUILDS, not every registered type: a
    # `document` or `dataset` is valid metadata but has no
    # generator, and settling on one would build a fullstack
    # app for it and lock the slug out of any repeat call.
    # Where nothing starts an app backend, html-app is the only
    # buildable type (`GenState.buildable_types`).
    state.final_artifact_type = (
        claimed_type if claimed_type in state.buildable_types
        else state.artifact_type
    )
    state.gathering_notes = render_gathering_notes(inp)
    state.assumptions = string_list(inp.get("assumptions"))
    state.open_points = string_list(inp.get("open_points"))
    state.declared_sources = string_list(inp.get("data_sources"))
    # On the hot path the gathering loop had the data tools and
    # used them, so a source it declares is one it worked with.
    # `web_calls` counts as much as `scratchpad_execs`: a source
    # that IS a web page is verified by having been fetched, and
    # demanding a scratchpad cell for it would send every
    # web-sourced request through the emergency data loop to
    # re-download an article that was already read. An html-app
    # source whose rows the calling agent passed in is verified
    # by the `known_data` mark (`known_data_usable`). The
    # unverified list is what that loop reads, and after a
    # correction it is filled by `redraw_brief`, not here.
    covered = known_data_sources(inp, usable=known_data_usable(state))
    executed = bool(state.scratchpad_execs or state.web_calls)
    state.unverified_sources = (
        []
        if executed
        else [s for s in state.declared_sources if source_key(s) not in covered]
    )
    state.known_data_verified = (
        []
        if executed
        else [s for s in state.declared_sources if source_key(s) in covered]
    )
    state.gathering_complete = True


async def run_gathering_loop(state: "PrdState") -> None:
    """Run phase 1 to completion (or until MAX_ROUNDS is exhausted).

    Mutates `state` in place:
      - `state.messages` gains this call's kickoff/continue message plus
        every round's assistant/tool_result blocks — re-entrant: a second
        call (from the orchestrator's `back_to_gathering` branch) appends
        rather than resetting, so phase 2's exchange survives.
      - `state.qa_log` gains one entry per `ask_user` call actually asked.
      - `state.final_artifact_type` / `state.gathering_notes` are set by
        `finish_gathering`. Left as `""` / the model's last text if the
        loop exhausts `MAX_ROUNDS`, or the model stops without calling
        `finish_gathering` — both are the best-effort case the caller
        (orchestrator.run) falls back on.
    """
    budget = gathering_question_budget(state.session, act_first=state.act_first)
    # One array for the whole shared-prefix region; availability per step is
    # decided in code by `sub_tools.rejection_for`, not by dropping entries.
    tools = state.pipeline_tools
    system = state.pipeline_system
    step = sub_tools.STEP_GATHERING

    if not state.messages:
        state.messages.append({
            "role": "user",
            "content": prompts.build_call_kickoff(state)
            + ("\n\n" + state._pipeline_kickoff_evidence if state._pipeline_kickoff_evidence else "")
            + "\n\n"
            + prompts.step_message(step, state),
        })
    else:
        state.messages.append({
            "role": "user",
            "content": prompts.step_message(
                step, state, extra=prompts.GATHERING_CONTINUE
            ),
        })

    state.step_started(sub_tools.STEP_GATHERING)
    questions_asked = 0
    nudged_to_finish = False

    for round_idx in range(MAX_ROUNDS):
        if state.winding_down():
            # Stop collecting and let the caller write down what we have.
            # `gathering_complete` stays False, which is also condition 1 of
            # the emergency data loop — so a continuation automatically
            # re-checks the data this run never finished vouching for.
            state.record("gathering", "stopped_over_budget", f"after round {round_idx}")
            state.gathering_complete = False
            return
        role = "planning" if round_idx == 0 else "coding"
        await sub_tools.signal_thinking(state.session)
        room = await sub_tools.call_with_room(
            state, step, role=role, system=system, messages=state.messages,
            tools=tools, round_idx=round_idx,
        )
        response = room.response
        if room.truncated:
            # Cut off without a retry or after one: half a summary must not
            # become the notes, and a damaged call must not run.
            # `gathering_complete` stays False, so the emergency data loop
            # re-checks the data.
            state.record("gathering", "truncated", f"round {round_idx}")
            state.gathering_complete = False
            return

        if not response.tool_calls:
            text = (response.content or "").strip()
            if (
                (state.scratchpad_execs or state.web_calls)
                and not nudged_to_finish
                and not state.question_unanswered
                and not state.winding_down()
                and round_idx < MAX_ROUNDS - 1
            ):
                nudge = (
                    "You finished running source steps without calling `finish_gathering`. "
                    "Call `finish_gathering` now with the confirmed `artifact_type`, "
                    "`summary`, and `data_sources` so the build can proceed (or run "
                    "`scratchpad` if more data is still needed)."
                )
                nudged_to_finish = True
                if text:
                    state.messages.append({"role": "assistant", "content": text})
                    state.messages.append({"role": "user", "content": nudge})
                elif state.messages and state.messages[-1].get("role") == "user":
                    # Merge into the preceding user/tool_result turn so strict
                    # user/assistant alternation holds on every provider (never
                    # emitting an empty assistant turn or consecutive user turns).
                    last = state.messages[-1]
                    prev_content = last.get("content")
                    if isinstance(prev_content, list):
                        state.messages[-1] = {
                            **last,
                            "content": [*prev_content, {"type": "text", "text": nudge}],
                        }
                    else:
                        prefix = str(prev_content or "")
                        merged = f"{prefix}\n\n{nudge}" if prefix else nudge
                        state.messages[-1] = {**last, "content": merged}
                else:
                    state.messages.append({"role": "user", "content": nudge})
                state.trace_log.node("gathering", "nudge_finish", detail=text[:120] or "(empty)")
                continue
            state.gathering_notes = text
            # Recorded in `messages` too, not just `gathering_notes` — phase
            # 2 (`draft_brief`, `write_prd`) reads only `state.messages`, so
            # without this the model's entire best-effort summary would be
            # silently dropped and draft_brief would work from the bare
            # kickoff alone.
            if state.gathering_notes:
                state.messages.append({"role": "assistant", "content": state.gathering_notes})
            state.trace_log.node("gathering", "done", detail=state.gathering_notes[:200])
            return

        state.messages.append(
            {"role": "assistant", "content": protocol.assistant_blocks(response)}
        )

        result_blocks: list[dict] = []
        finished = False
        batch_failed = False
        # A step the page builder's read-only rule refused: not a failure to
        # fix, but completion waits for the next response, unless this round
        # is the last.
        batch_refused = False
        for call_index, tc in enumerate(response.tool_calls):
            if tc.parse_error:
                batch_failed = True
                result_blocks.append(protocol.malformed_input_result(tc))
                continue

            name = tc.name
            inp = tc.input or {}

            # Availability is enforced here, not by editing the tool array:
            # the array is part of the cached prefix and has to stay
            # byte-identical across every call in phases A-D.
            reason = sub_tools.rejection_for(
                step, name, questions_left=budget - questions_asked
            )
            if reason is None and name in ("web_search", "web_fetch") and name not in state.web_tools:
                if not state.internet_research:
                    reason = (f"`{name}` is not available: internet research is turned off for "
                              "this session. Use the connected data sources and the user's files.")
                else:
                    reason = (f"`{name}` is not available in this session. Fetch pages and APIs "
                              "with code in the scratchpad.")
            if reason is not None:
                state.trace_log.tool_rejected(node=step, tool=name, reason=reason)
                result_blocks.append(protocol.tool_result(tc.id, reason))
                continue

            if name == "finish_gathering":
                # The last round has no next response to finish in, so there a
                # finish after a refused step stands, with the data it has.
                wait_for_next = batch_refused and round_idx < MAX_ROUNDS - 1
                if batch_failed or wait_for_next or call_index != len(response.tool_calls) - 1:
                    if batch_failed:
                        reason = "A source execution in this batch failed; inspect and fix it before finishing."
                    elif wait_for_next:
                        reason = "Not finished: " + _REFUSED_IN_BATCH
                    else:
                        reason = "finish_gathering must follow all source tool calls in the batch."
                    state.trace_log.tool_rejected(node=step, tool=name, reason=reason)
                    result_blocks.append(protocol.tool_result(tc.id, reason))
                    continue
                _complete_gathering(state, inp)
                result_blocks.append(protocol.tool_result(tc.id, "ok"))
                finished = True
            elif name == "ask_user":
                # The exhausted-budget case is handled by the gate above, so
                # reaching here means there is a question left to spend.
                outcome = await sub_tools.dispatch_ask_user(state.session, inp)
                questions_asked += 1
                if outcome["status"] == "timeout":
                    state.question_unanswered = True
                state.record_qa(outcome["question"], outcome["answer_summary"])
                state.trace_log.node(
                    "ask_user", outcome["status"],
                    detail=f"{outcome['question']} -> {outcome['answer_summary']}",
                )
                result_blocks.append(protocol.tool_result(tc.id, outcome["tool_result"]))
            elif name == "scratchpad":
                from anton.core.tools.tool_handlers import handle_scratchpad
                from .. import static_gathering

                completion = inp.get("complete_static_artifact")
                atomic = static_gathering.enabled(state) and completion is not None
                before = static_gathering.fingerprint(state.artifact_path) if atomic else None
                execution_input = {k: v for k, v in inp.items() if k != "complete_static_artifact"}
                # The page builder only reads: the write gate refuses, with no
                # card, a cell that would need one.
                outcome = await handle_scratchpad(state.session, execution_input, origin="page_builder")
                skipped = protocol.skipped_step(outcome=outcome, inp=inp)
                if skipped is not None:
                    state.skipped_steps.append(skipped)
                    batch_refused = True
                elif scratchpad_action(inp) == "exec" and not _exec_ran(outcome):
                    batch_failed = True
                content = protocol.unwrap_outcome(outcome)
                state.trace_log.scratchpad(node="scratchpad", input=inp, output=content)
                # Raw material for `notes.render_exec_notes`: the working
                # data-access code is what phase E needs, and it must not
                # depend on the model mentioning it in a summary. Only a cell
                # that RAN counts: a live run once recorded an exec
                # the single-scratchpad guard had refused, and both generators
                # received its code with the refusal text as its "Output".
                if scratchpad_action(inp) == "exec" and inp.get("code") and _exec_ran(outcome):
                    state.scratchpad_execs.append({
                        "name": inp.get("name"),
                        "code": inp.get("code"),
                        "output": protocol.result_text(content),
                    })
                if atomic:
                    try:
                        if (not isinstance(completion, dict) or not isinstance(completion.get("summary"), str)
                                or not isinstance(completion.get("data_sources"), list)
                                or not all(isinstance(s, str) for s in completion["data_sources"])):
                            raise ValueError("Completion metadata needs a summary and source names.")
                        if batch_refused:
                            raise ValueError(_REFUSED_IN_BATCH)
                        if (scratchpad_action(inp) != "exec" or not inp.get("code") or not _exec_ran(outcome)
                                or batch_failed or call_index != len(response.tool_calls) - 1):
                            raise ValueError("Completion requires a successful exec after all source work in this response.")
                        static_gathering.validate_handoff(state.artifact_path, before)
                        _complete_gathering(state, {**completion, "artifact_type": "html-app"})
                        state.record("atomic_gather", "done", "successful exec and fresh validated canonical data")
                        content = protocol.result_text(content) + "\nStatic evidence collection completed from the validated data handoff."
                        finished = True
                    except (OSError, ValueError, RecursionError) as error:
                        content = protocol.result_text(content) + "\nCollection remains open: " + str(error)
                        state.trace_log.tool_rejected(node=step, tool="complete_static_artifact", reason=str(error))
                result_blocks.append(protocol.tool_result(tc.id, content))
            elif name in ("web_search", "web_fetch"):
                handler, field = _web_tools()[name]
                # Both fallbacks answer with a `ToolOutcome`;
                # the model, the trace and `web_notes` all want its text, not
                # the dataclass repr — same unwrap as the scratchpad branch.
                outcome = await handler(state.session, inp)
                if getattr(outcome, "ok", None) is False:
                    batch_failed = True
                content = protocol.unwrap_outcome(outcome)
                state.trace_log.scratchpad(node=name, input=inp, output=content)
                # Raw material for `notes.render_web_notes`; the field the
                # call was made with (`query` or `url`) is what the notes cite.
                call = {"kind": name, "query": "", "url": "", "title": ""}
                call[field] = str(inp.get(field) or "")
                call["excerpt"] = content if isinstance(content, str) else str(content)
                state.web_calls.append(call)
                result_blocks.append(protocol.tool_result(tc.id, content))
            else:
                result_blocks.append(
                    protocol.tool_result(tc.id, f"Error: unknown sub-tool `{name}`.")
                )

        state.messages.append({"role": "user", "content": result_blocks})
        if finished:
            state.trace_log.node(
                "gathering", "done",
                detail=f"finish_gathering: type={state.final_artifact_type}",
            )
            return

    # MAX_ROUNDS exhausted without finish_gathering — best-effort; caller
    # checks state.final_artifact_type (still "") to detect this case.
    state.trace_log.node("gathering", "fail", detail="MAX_ROUNDS exhausted without finish_gathering")
