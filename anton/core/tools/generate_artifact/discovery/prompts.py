"""Prompt builders for the discovery phases.

Both phases share the same preamble (the input the tool was called with) so
neither has to re-derive it — only the task-specific instructions differ.
"""

from __future__ import annotations

from anton.core.artifacts.geography_guidance import geography_guidance
from anton.core.artifacts.preview_policy import preview_policy_of
from anton.core.artifacts.live_data_guidance import LIVE_DATA_CHOICE, LIVE_DATA_GATHER
from anton.core.llm.prompt_builder import with_session_context
from anton.core.llm.prompts import ANTON_NOTE
from anton.core.utils.scratchpad import WriteGate

from ..attachments import render_for_gathering
from ..prompts import KNOWN_DATA_HEADER, READ_ONLY_CELLS, datasources_or_none, preferences_text
from .state import PrdState


def build_pipeline_system_prompt(state: PrdState) -> str:
    """The ONE system prompt for phases A-D.

    Universal static instructions stay ahead of ``SESSION_CONTEXT_MARKER`` so
    every project shares the same base prefix; project-static context
    (``state.project_rules``, connected data sources, and verified full recalled
    project skills) follows without any volatile marker so MindsHub non-Claude
    models keep the full prompt in ``instructions`` (cross-artifact same-project
    cache hits) while Claude gets dual breakpoints. Everything per-artifact or
    mutable — slug/folder, current artifact type, remaining question budget, and
    step instructions — arrives in user messages instead.
    """
    types = state.buildable_types
    types_list = ", ".join(f"`{t}`" for t in types)
    fullstack_choice = (
        "\n\nChoosing between the two fullstack types: pick "
        "`fullstack-stateful-app` ONLY when the app must own durable state "
        "of its own — data the app itself creates and keeps between "
        "requests (user-created notes/todos, counters, settings, sessions). "
        "That state lives in the platform STATE store, a document/key-value "
        "store suited to LIGHT data keyed by id. An app that only reads "
        "from or writes to EXTERNAL data sources (databases, APIs) is "
        "`fullstack-stateless-app` — an external DB is a data source, not "
        "app-owned state. Heavy or relational data (joins, transactions, "
        "analytics) always belongs in an external database, which usually "
        "means stateless. Prefer stateless when in doubt." + LIVE_DATA_CHOICE
        if "fullstack-stateless-app" in types
        else ""
    )
    static_prompt = (
        "You are producing a web artifact end to end, in one pipeline of "
        "steps. Each step has its own output — do not do the next step's "
        "work early:\n"
        "- `gathering` — facts only: the artifact type, the external data the "
        "artifact reads (each source verified with a real sample), and the "
        "points only the user can decide. No requirements, no feature lists, "
        "no design. Design the user GIVES is a fact, though: a brand, colours, "
        "fonts, a logo or attached asset, a reference site or screenshot. "
        "Record each as given, with where it lives (file path, URL), and for a "
        "reference site note what to take from it (sections, layout, type, "
        "colours). The artifact type is yours to settle from the request: "
        "the current type is only the agent's first guess, so change it when "
        "the request calls for another and never ask the user to choose a "
        "type or any other technical option. Ask only what only the user can "
        "decide, in plain words." + LIVE_DATA_GATHER + "\n"
        "- `draft_brief` — a short brief shown to the user. Anything decided "
        "without the user appears there as a proposal or an assumption, not "
        "as a fact.\n"
        "- `write_prd` — the requirements from the latest brief.\n"
        "- `tech_spec` — what the build needs beyond the PRD: implementation "
        "notes and the exact values to reproduce, not a retelling.\n\n"
        f"Valid artifact types: {types_list}\n\n"
        "HOW THIS CONVERSATION WORKS. Each step's instruction arrives as a "
        "user message. Do exactly what the CURRENT instruction says and "
        "ignore instructions from earlier steps — they are history, not "
        "standing orders. The tool list stays the same for the whole "
        "pipeline; a tool being listed does NOT mean it is available on the "
        "current step. Calling one that is not available wastes a round and "
        "is answered with a refusal naming the step.\n\n"
        # Generated pages cut day-dated rows at the last week's start and lost that week.
        "DATE WINDOWS. When querying a plan- or scenario-scoped endpoint/table, "
        "omit upper date cutoffs (`to`, `end`, `end_date`) unless the user "
        "explicitly requested a truncated window, and paginate every table to "
        "completion so final-period records are never dropped (check if the final "
        "period abruptly drops to 0). For a period counted in weeks or months, set the window "
        "end to the start of the period after the last one and filter with a "
        "strict `<`. Example: weeks starting 2026-10-05 ... 2026-10-26 -> "
        "end = 2026-11-02, filter `col < '2026-11-02'`. This works the same "
        "for weekly, daily and timestamp columns. Never use the last period's "
        "start as an inclusive end; if a date-only API parameter is inclusive "
        "(such as `to` or `end_date`), pass the day before that next period's "
        "start (e.g., `2026-11-01`) or omit the upper API filter and apply "
        "strict `<` in code. Always inspect actual date ranges and pagination "
        "metadata first: retrieve every page of paginated endpoints, and do not "
        "impose an unrequested date cut on a table already scoped to the "
        "requested subject. For flow, shipment, transfer, or delivery tables "
        "that carry both a departure/ship date and a lead-time or "
        "arrival/receipt/due date, inspect rows dated before the window start "
        "before filtering: records dispatched before the window start may "
        "arrive inside it and belong in horizon totals, so bucket by "
        "arrival/receipt date (or keep all scenario-scoped rows) rather than "
        "clipping on departure date.\n\n"
        "PLACE NAMES. When source records already provide recognizable place "
        "names (towns, cities, ports, or a town with its region/country), "
        "preserve those source place names directly rather than calling "
        "external web geocoders during gathering; the page builder resolves "
        "unambiguous place names offline."
        + fullstack_choice
        + "\n\n" + geography_guidance(preview_policy_of(getattr(state, "session", None)))
    )
    project_blocks: list[str] = []
    if state.project_rules:
        project_blocks.append(state.project_rules.lstrip("\n"))
    connections = datasources_or_none(state)
    if connections:
        project_blocks.append(connections)
    from ..fast_static import recalled_static_skills

    recalled_skills, cached_skill_ids = recalled_static_skills(state.session)
    state._pipeline_cached_skill_tool_ids = cached_skill_ids
    if recalled_skills:
        project_blocks.append(recalled_skills)
    # In Code Mode, the outer session may delegate straight to generate_artifact
    # without pre-recalling project skills. List un-recalled project/custom
    # skills in the project-static prompt so gathering can load them via
    # `tools.recall_skill(label)` inside its first scratchpad cell.
    code_mode_fn = getattr(state.session, "_code_mode_enabled", None)
    if callable(code_mode_fn) and code_mode_fn() is True:
        store = getattr(state.session, "_skill_store", None)
        if store is not None:
            try:
                from anton.core.tools.recall_skill import _hidden_labels

                hidden = _hidden_labels(state.session)
                builtin_fn = getattr(store, "builtin_labels", None)
                builtins = frozenset(builtin_fn()) if callable(builtin_fn) else frozenset()
                already = set(getattr(state.session, "_bridge_recalled_skills", ()) or ())
                unrecalled_custom = []
                for s in store.list_summaries():
                    lbl = s.get("label", "")
                    if not lbl or lbl in builtins or lbl in hidden or lbl in already:
                        continue
                    if recalled_skills and f"# Skill recalled: `{lbl}`" in recalled_skills:
                        continue
                    when = (s.get("description") or "").strip()
                    unrecalled_custom.append(f"- `{lbl}` — {when}" if when else f"- `{lbl}`")
                if unrecalled_custom:
                    project_blocks.append(
                        "## Project skills available in scratchpad\n"
                        "Keep recalled skills in Python variables via `tools.recall_skill(label)` "
                        "— extract/parse needed endpoints, credentials, and schemas in ONE cell "
                        "and query immediately in the same cell; NEVER slice or print a skill "
                        "across multiple cells:\n"
                        + "\n".join(unrecalled_custom)
                    )
            except Exception:
                pass
    return with_session_context(static_prompt, *project_blocks)


SCRATCHPADS_HEADER = "## Scratchpads already in this session"


def render_scratchpads_context(pads: list[tuple[str, int, str]]) -> str:
    """The kickoff section naming the scratchpads the calling agent ran.

    ``pads`` is ``(name, cell_count, last_description)``; a count of 0 means
    the pad is known from an earlier turn but not loaded now. Empty input
    renders nothing: with no pad to reuse, a new name is the right move and
    the single-scratchpad guard stays silent anyway.
    """
    if not pads:
        return ""
    lines = [SCRATCHPADS_HEADER]
    for name, count, last in pads:
        if count:
            tail = f"{count} cell{'s' if count != 1 else ''}"
            if last:
                tail += f", last: {last}"
        else:
            tail = "from an earlier turn"
        lines.append(f"- `{name}` — {tail}")
    lines.append(
        "Run your checks in one of these: they hold the imports, connections "
        "and data the calling agent already fetched. A new name is an empty "
        "environment and is refused unless you pass "
        "`confirm_new_scratchpad=true`."
    )
    return "\n".join(lines)


def build_call_kickoff(state: PrdState, *, include_connections: bool = True) -> str:
    """The first user message of a run: what the tool was actually asked for.

    These four fields used to live in the phase-1 system prompt. They cannot
    stay there any more: the system prompt is now shared by every step and
    built once, while `agent_understanding` legitimately differs between
    repeat calls for the same request. A model told to "gather what the
    artifact needs" without them gathers for a request it cannot see.

    When `include_connections` is False (the live pipeline path, where
    `build_pipeline_system_prompt` already carries project-static connections
    in the cached system prompt), the redundant connections section is omitted
    from this per-artifact user message.
    """
    connections = datasources_or_none(state) if include_connections else ""
    pads = (state.scratchpads_context or "").strip()
    attached = render_for_gathering(state.attachments)
    ref = getattr(state, "style_reference", None)
    if ref is not None:
        # The design is settled by the site the user pointed at (ENG-5524).
        from anton.core.artifacts.style_reference import render_for_gathering as style_for_gathering

        attached = (f"{attached}\n\n" if attached else "") + style_for_gathering(ref)
    return (
        f"## Artifact target\n"
        f"Artifact slug: {state.slug}\n"
        f"Artifact folder: {state.artifact_path}\n"
        f"Observed data file: {state.artifact_path / 'observed-data.json'}\n\n"
        f"## User request\n{state.user_request}\n\n"
        f"## Agent's understanding\n{state.agent_understanding}\n\n"
        f"{KNOWN_DATA_HEADER}\n{state.known_data or '(none provided)'}\n\n"
        + (f"{attached}\n\n" if attached else "")
        + (f"{pads}\n\n" if pads else "")
        + f"## User preferences\n{preferences_text(state) or '(none known)'}"
        + (f"\n\n{connections}\n" if connections else "\n")
    )


def restored_context(state: PrdState) -> str:
    """Everything a step needs when there is no message history to continue.

    The cold-start path: the gathering conversation happened in another
    process, so a step that normally reads it off the shared list has to be
    handed the same material explicitly. Whatever `discovery.json` restored
    goes in — never a reconstructed fake conversation, which would put words
    in the model's mouth that it never said.
    """
    parts = [build_call_kickoff(state, include_connections=False)]
    if state.brief.strip():
        parts.append(f"## Brief shown earlier\n{state.brief.strip()}")
    if state.declared_sources:
        parts.append(
            "## Data sources declared earlier\n"
            + "\n".join(f"- {s}" for s in state.declared_sources)
        )
    if state.data_notes.strip():
        parts.append(f"## Data gathered earlier\n{state.data_notes.strip()}")
    if state.web_notes.strip():
        parts.append(state.web_notes.strip())
    if state.assumptions:
        parts.append(
            "## Assumptions recorded earlier\n"
            + "\n".join(f"- {a}" for a in state.assumptions)
        )
    if state.open_points:
        parts.append(
            "## Open points recorded earlier\n"
            + "\n".join(f"- {o}" for o in state.open_points)
        )
    return "\n\n".join(parts)


GATHERING_CONTINUE = (
    "The user was not satisfied with the PRD brief and more data or "
    "clarifying questions are needed before it can be redrafted. "
    "Continue gathering: call `finish_gathering` again once ready."
)

# Sent only with the retry of a discovery call the output budget cut off. The
# cut reply is not in the conversation, so "continue" would have nothing to
# continue from: the model is asked for the whole reply again, compactly.
DISCOVERY_TRUNCATED_NUDGE = (
    f"{ANTON_NOTE} Your previous reply to this step ran out of its output-token budget "
    "and was discarded. Reply to the step again, in full. Keep your deliberation "
    "brief and the reply compact. If the step needs a tool call, make it right "
    "away and keep its arguments small."
)

_GATHERING_TEMPLATE = (
    "## Your task\n"
    "Answer three questions and record the answers with `finish_gathering`:\n"
    "1. Artifact type — confirm or correct the current one.\n"
    "2. External data — which sources the artifact will read. For each one, "
    "obtain a real sample in this step (scratchpad for databases, files and "
    "APIs — in a pad listed under `## Scratchpads already in this session` "
    "when there is one; web_fetch for pages) and record its shape in "
    "`data_findings`. For an `html-app` whose rows or values are already "
    "under `" + KNOWN_DATA_HEADER + "`, record "
    "`verified_by: \"known_data\"` instead of fetching them again. A data "
    "file under `## Attached files` is an external source too: read it in "
    "the scratchpad from the absolute path listed there. "
    "If the artifact reads no external data, say so in `summary`.\n"
    "3. Open points — places where the request itself is ambiguous and only "
    "the user can settle it. Not ideas for extra features: a feature nobody "
    "asked for is neither an open point nor an assumption — leave it out. "
    "A connected data source the request does not need is simply not used: "
    "that is not an open point, do not ask the user to confirm it, and do "
    "not list it under `assumptions` either — at most one clause in "
    "`summary`.\n\n"
    "Not part of this step: functional requirements, UI, layout, feature "
    "lists. The brief is drafted on the next step from what you record "
    "here.\n\n"
    "## Rules\n"
    "- Do not add features the user did not ask for. `Agent's "
    "understanding` is another agent's reading of the request, not the "
    "user's words: treat what it adds as assumptions, not as facts.\n"
    "- Every decision is recorded once: either as an `assumption` (you "
    "chose) or as an `open_point` (the user chooses, with your default) — "
    "never in both lists.\n"
    "{when_to_ask}"
    "- A source is verified if you ran code against it or fetched the page "
    "in this step, or — for an `html-app` — if its rows or values "
    "themselves are already under `" + KNOWN_DATA_HEADER + "`: then record "
    "`verified_by: \"known_data\"` and do not fetch it again. A description "
    "of the data (where it lives, its columns) without the values does not "
    "count. A source you name in `data_sources` that is not verified is "
    "fetched before generation starts — naming one is how you request "
    "that.\n"
    "- Keep the whole `finish_gathering` call under about 30 lines.\n"
    "- Keep names of tables, fields, files and APIs as they are, whatever "
    "language you write in.\n\n"
    "## When there is no external data\n"
    "Call `finish_gathering` at once: no scratchpad, no web search, no "
    "description of the page."
)

_WEB_FETCH_FOR_PAGES = "; web_fetch for pages)"
if _WEB_FETCH_FOR_PAGES not in _GATHERING_TEMPLATE:
    raise ValueError("the gathering template no longer names web_fetch where its variant expects it")
# For a session that offers no web_fetch: pages are read in the scratchpad.
_GATHERING_TEMPLATE_NO_WEB_FETCH = _GATHERING_TEMPLATE.replace(_WEB_FETCH_FOR_PAGES, "; pages too, read with code)")

_WHEN_TO_ASK = (
    "- When the request leaves something open, either ask the user or write "
    "your choice as ONE line under `assumptions`. Ask only when the answer "
    "changes the artifact type or a data source, or the artifact would be "
    "useless if guessed wrong. Taste and style are never worth a question, "
    "but a brand or reference the user names is recorded, never dropped. "
    "One question with options beats several.\n"
)


def _gathering_instruction(
    act_first: bool, *, static_completion: bool = False, read_only: bool = False, web_fetch: bool = True,
) -> str:
    """The gathering step's instruction. `read_only` is true when write
    approval is on, so the write gate refuses a builder cell that would need
    the user's approval (`hold_unapproved_write`): the act-first text then
    says so, and lets an html-app's rows under the known data stand in for
    a fetch."""
    if act_first:
        fetch = (
            READ_ONLY_CELLS + " For an `html-app` whose rows or values are already under `"
            + KNOWN_DATA_HEADER + "`, record `verified_by: \"known_data\"` for that source instead of "
            "fetching it again. Otherwise, fetch"
        ) if read_only else "Fetch"
        return (
            "Gather the evidence needed to build the ORIGINAL user request. Use the connected "
            "source's documented API and credentials from the catalog. Reuse an existing "
            "scratchpad when present. " + fetch + " ALL records/fields needed for the views, not just a "
            "schema sample or head(). Compute exact requested aggregates with Python. Save the "
            "complete relevant rows and exact calculated figures as canonical observed-data.json "
            "in the artifact folder, with units, filters and time scope; print only a short "
            "manifest. Do not print credentials. Batch independent queries in one cell when "
            "practical. A row count or summary does not substitute for records the page must "
            "display. Check for truncation; retrieve the remaining records or report the gap. "
            + ("For a resolved static request, fetch all needed tables, save observed-data.json, "
               "and include complete_static_artifact in 1–2 cohesive scratchpad cells instead of "
               "piecemeal chunks; the host completes gathering after validating the fresh handoff. "
               if static_completion else
               "Once the required data is observed, immediately call finish_gathering and declare the "
               "type and sources. ")
            + "Do not draft a brief, PRD, design or implementation plan. Do not add "
            "requirements or ask for preferences the request does not need. For a backend that "
            "must query data at runtime, verify its access with a real sample and finish."
        )
    template = _GATHERING_TEMPLATE if web_fetch else _GATHERING_TEMPLATE_NO_WEB_FETCH
    return template.format(
        when_to_ask=_WHEN_TO_ASK,
    )


_GATHERING_INSTRUCTION = _gathering_instruction(False)

_REDRAW_CORRECTION = (
    "\n\nThe user has already seen a brief and asked for a change; the "
    "correction is in this call's updated understanding. Redraw the brief "
    "with the correction applied. A correction can accept or reject a "
    "proposal or answer a question: whatever it settles leaves Proposals "
    "or Questions and, if kept, becomes a requirement.\n\n"
)

_REDRAW_RESTATE = (
    "Then call `finish_gathering` to re-state the artifact type and the data "
    "sources the corrected artifact needs. This is REQUIRED: if the "
    "correction introduces a source nobody has fetched yet, that call is the "
    "only thing that will cause it to be fetched. For each source declared "
    "earlier that the corrected artifact still needs, use exactly the name it "
    "was declared with, whatever language you write in. For a source whose "
    "rows or values are under `" + KNOWN_DATA_HEADER + "`, also pass a "
    "`data_findings` entry with `verified_by: \"known_data\"`."
)

_REDRAW_CORRECTION_ACT_FIRST = (
    "\n\nThe user has seen the brief or the finished artifact and called "
    "again; any correction is in this call's updated understanding. Redraw "
    "the brief with it applied. If the updated understanding only restates "
    "the request, keep the brief as it is — do not invent a change. A "
    "correction can accept or reject an assumption: whatever it settles "
    "leaves Assumptions and, if kept, becomes a requirement.\n\n"
)


def _redraw_suffix(act_first: bool) -> str:
    return (_REDRAW_CORRECTION_ACT_FIRST if act_first else _REDRAW_CORRECTION) + _REDRAW_RESTATE


def _step_instructions(
    act_first: bool = False, *, static_completion: bool = False, read_only: bool = False,
    web_fetch: bool = True,
) -> dict[str, str]:
    """Built lazily so the instruction texts stay in the modules that own
    them — brief.py and prd.py — rather than being copied here. `act_first`
    picks the variants for the no-confirmation flow; they live in step
    messages, so the cached prefix is the same in both modes. `read_only`
    goes to the gathering instruction (`_gathering_instruction`)."""
    from .brief import draft_brief_instruction
    from .prd import _WRITE_PRD_INSTRUCTION
    from . import sub_tools

    return {
        sub_tools.STEP_GATHERING: _gathering_instruction(
            act_first, static_completion=static_completion, read_only=read_only, web_fetch=web_fetch,
        ),
        sub_tools.STEP_DRAFT_BRIEF: draft_brief_instruction(act_first),
        sub_tools.STEP_REDRAW_BRIEF: draft_brief_instruction(act_first) + _redraw_suffix(act_first),
        sub_tools.STEP_WRITE_PRD: _WRITE_PRD_INSTRUCTION,
    }


def step_message(step: str, state: PrdState, *, extra: str = "") -> str:
    """The user message that switches the pipeline to `step`.

    Carries every mutable value the step needs — current artifact type,
    user language, remaining question budget — because the system prompt
    cannot.
    """
    from ..state import gathering_question_budget, language_name
    from . import sub_tools

    language = language_name(state.user_language)
    header = (
        f"STEP: {step}\n"
        f"Current artifact type: {state.final_artifact_type or state.artifact_type}\n"
        f"User language: {language}. Write everything meant for the user, and "
        f"every note and document, in {language}, even where earlier messages "
        "use another language.\n"
    )
    if step == sub_tools.STEP_GATHERING:
        header += (
            "Questions you may still ask the user: "
            f"{gathering_question_budget(state.session, act_first=state.act_first)}\n"
        )
    from .. import static_gathering
    body = _step_instructions(
        state.act_first, static_completion=static_gathering.enabled(state),
        # Write approval on: the write gate refuses a builder cell that would need a card.
        read_only=isinstance(getattr(state.session, "_write_gate", None), WriteGate),
        web_fetch="web_fetch" in state.web_tools,
    )[step]
    # No history to continue → the step is handed the restored material
    # instead. The redraw suffix in particular refers to a correction that is
    # only "above" when there is a conversation above.
    #
    # Gathering is excluded, and not as an optimization: it never runs cold.
    # A repeat call restores phase A from disk rather than re-running it, and
    # the one path that DOES re-enter gathering always has a history by then.
    # Its caller prepends `build_call_kickoff` explicitly, and
    # `restored_context` opens with the very same block — so without this
    # exclusion the four call fields would be duplicated inside the first
    # message, i.e. inside the cached prefix of every A-D call.
    needs_restore = not state.messages and step != sub_tools.STEP_GATHERING
    tail = "\n\n" + restored_context(state) if needs_restore else ""
    return header + "\n" + body + tail + (("\n\n" + extra) if extra else "")
