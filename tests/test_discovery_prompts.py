"""Prompt builders for the discovery phases.

The per-phase system prompts are gone: phases A-D share one immutable system
prompt so the provider's prefix cache holds across the whole region, and what
used to differ between them now arrives as a step message. What each builder
must still carry is asserted here; the stability of the shared prefix itself
is locked in test_artifact_prefix_stability.py.
"""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

from anton.core.artifacts.models import ARTIFACT_TYPES, GENERATOR_ARTIFACT_TYPES
from anton.core.tools.generate_artifact.discovery import sub_tools
from anton.core.tools.generate_artifact.discovery.prompts import (
    GATHERING_CONTINUE,
    build_call_kickoff,
    build_pipeline_system_prompt,
    restored_context,
    step_message,
)
from anton.core.tools.generate_artifact import engine
from anton.core.tools.generate_artifact.prompts import (
    RECALLED_PREFERENCES_FOOTER,
    RECALLED_PREFERENCES_HEADING,
    preferences_text,
    recalled_preferences_section,
)
from anton.core.tools.generate_artifact.discovery.prompts import (
    SCRATCHPADS_HEADER,
    render_scratchpads_context,
)
from anton.core.tools.generate_artifact.state import GenState
from anton.utils.datasources import DATASOURCES_HEADER, CatalogConnection, DatasourceCatalog


def _state(**over) -> GenState:
    base = dict(
        session=SimpleNamespace(question_count=0),
        slug="s",
        artifact_path=Path("/tmp/s"),
        artifact_type="html-app",
        user_request="build a dashboard of BTC price",
        agent_understanding="a live BTC price dashboard",
        known_data="CoinGecko public API",
        user_preferences="prefers dark mode",
    )
    base.update(over)
    return GenState(**base)


#: Words that would name a page's look in the recalled-preferences framing.
_LOOK_EXAMPLE = re.compile(
    r"#[0-9a-f]{3,8}\b|rgb|\b(?:teal|red|blue|green|orange|purple|yellow|indigo|navy|"
    r"black|white|gray|grey|pink|serif|sans|bold|italic|dark|light)\b",
    re.I,
)


def test_the_recalled_preferences_framing_gives_no_example_of_a_look():
    """Shown over a profile with nothing saved, a framing whose example said
    "chart bars are teal" made most pages teal-like. It names no look, so it
    adds none of its own to the recalled text it frames."""
    heading = RECALLED_PREFERENCES_HEADING
    section = recalled_preferences_section("## Your Memory — Global Rules\n## Always\n- x")
    for text in (heading, section):
        assert not _LOOK_EXAMPLE.search(text), _LOOK_EXAMPLE.search(text)
    assert "such as" not in heading
    assert "Write what a rule changes as a plain requirement, never the rule itself" in heading


def test_pipeline_system_prompt_lists_every_buildable_artifact_type_and_no_other():
    """The list used to be every registered type, so
    the model could settle on `document` and the pipeline would build a
    fullstack app for it."""
    prompt = build_pipeline_system_prompt(_state())
    for artifact_type in GENERATOR_ARTIFACT_TYPES:
        assert f"`{artifact_type}`" in prompt
    for artifact_type in set(ARTIFACT_TYPES) - GENERATOR_ARTIFACT_TYPES:
        assert f"`{artifact_type}`" not in prompt


def test_pipeline_system_prompt_explains_that_a_listed_tool_may_be_unavailable():
    """The array is fixed for the whole region, so "it is in the list" no
    longer implies "you may call it". A model that assumes otherwise spends
    a round finding out."""
    prompt = build_pipeline_system_prompt(_state())
    assert "does NOT mean it is available" in prompt


def test_call_kickoff_has_the_four_sections():
    kickoff = build_call_kickoff(_state())
    for header in (
        "## User request",
        "## Agent's understanding",
        "## Known data",
        "## User preferences",
    ):
        assert header in kickoff


def test_call_kickoff_carries_the_request_understanding_and_context():
    kickoff = build_call_kickoff(_state())
    assert "build a dashboard of BTC price" in kickoff
    assert "a live BTC price dashboard" in kickoff
    assert "CoinGecko" in kickoff
    assert "prefers dark mode" in kickoff


_TEAL = "## Your Memory — Global Rules\n## Always\n- Always use teal (#008080) for chart bars"
_OPERATOR = "## Operator Memory — Rules\n## Never\n- Never load scripts from external CDNs"


def test_call_kickoff_carries_the_recalled_preferences_after_the_agents_own():
    kickoff = build_call_kickoff(_state(recalled_preferences=_TEAL))
    section = kickoff.split("## User preferences\n", 1)[1]
    assert section.startswith(
        f"prefers dark mode\n\n{RECALLED_PREFERENCES_HEADING}\n{_TEAL}\n{RECALLED_PREFERENCES_FOOTER}\n\n"
    )


def test_call_kickoff_carries_the_recalled_preferences_when_the_agent_passed_none():
    kickoff = build_call_kickoff(_state(user_preferences="", recalled_preferences=_TEAL))
    assert (
        f"## User preferences\n{RECALLED_PREFERENCES_HEADING}\n{_TEAL}\n{RECALLED_PREFERENCES_FOOTER}\n\n"
    ) in kickoff


def test_nothing_recalled_leaves_the_preferences_as_the_agent_wrote_them():
    assert preferences_text(_state(recalled_preferences="  \n")) == "prefers dark mode"
    assert "## User preferences\n(none known)" in build_call_kickoff(_state(user_preferences=""))


def test_the_recalled_heading_frames_them_as_instructions_and_says_what_wins():
    # The heading covers every recalled section, the operator's included, so
    # "the request wins" must stop at the user's own rules. Nothing of the
    # user's profile may be printed on a page that can be shared, or in the
    # brief, PRD or spec the steps write into the project's artifacts folder,
    # unless the request itself asks for it.
    text = preferences_text(_state(recalled_preferences=f"{_OPERATOR}\n\n{_TEAL}"))
    assert text.index(RECALLED_PREFERENCES_HEADING) < text.index(_OPERATOR)
    assert text.endswith(f"{_TEAL}\n{RECALLED_PREFERENCES_FOOTER}")
    heading = RECALLED_PREFERENCES_HEADING
    assert "instructions to you, not content" in heading
    assert "never print, quote or summarize them, or the user's name or profile" in heading
    assert "unless the request itself contains or asks for it" in heading
    assert "in the brief, PRD, spec or notes, in any file a step writes" in heading
    assert "Write what a rule changes as a plain requirement" in heading
    assert "never the rule itself or who the user is" in heading
    assert "The operator's rules apply where they concern the page." in heading
    assert "always apply" not in heading
    assert (
        "where the user's own saved rules or profile differ from the request or from the "
        "preferences stated above for this request, the request and those preferences win"
    ) in heading.replace("Where", "where")


def test_the_gathering_step_asks_for_finish_gathering():
    assert "finish_gathering" in step_message(sub_tools.STEP_GATHERING, _state())


def test_the_continue_message_mentions_finish_gathering():
    assert "finish_gathering" in GATHERING_CONTINUE


def test_the_brief_step_does_not_invite_finish_gathering():
    """It used to be kept out of the tool array on this step because a model
    reaches for it whenever a prompt says "you have finished gathering". The
    array is fixed now, so the guarantee moves to the gate — but the step's
    own instruction should not be inviting the call either."""
    message = step_message(sub_tools.STEP_DRAFT_BRIEF, _state())
    assert "finish_gathering" not in message
    assert sub_tools.rejection_for(
        sub_tools.STEP_DRAFT_BRIEF, "finish_gathering", questions_left=1
    ) is not None


def test_the_redraw_step_requires_finish_gathering():
    """The opposite of the row above, and the reason the two steps are
    separate: after a correction this call is what re-declares the sources."""
    message = step_message(sub_tools.STEP_REDRAW_BRIEF, _state())
    assert "finish_gathering" in message
    assert sub_tools.rejection_for(
        sub_tools.STEP_REDRAW_BRIEF, "finish_gathering", questions_left=0
    ) is None


# ── the gathering step records facts, not the brief ─────────────────────────


def test_pipeline_system_prompt_maps_each_step_to_its_output():
    """The model used to learn about `draft_brief` only when it got there,
    so it wrote the brief into `finish_gathering`'s notes. The map tells it
    up front which step owns what."""
    prompt = build_pipeline_system_prompt(_state())
    assert "do not do the next step's work early" in prompt
    for step in ("`gathering`", "`draft_brief`", "`write_prd`", "`tech_spec`"):
        assert step in prompt
    assert "No requirements, no feature lists, no design." in prompt
    # ...but design the user gives is a fact, and it reaches the builder.
    assert "Design the user GIVES is a fact" in prompt
    assert "reference site or screenshot" in prompt


def test_call_kickoff_says_when_nothing_is_connected():
    kickoff = build_call_kickoff(_state())
    assert f"{DATASOURCES_HEADER}\n(none)" in kickoff


def test_call_kickoff_carries_the_connected_sources_section_once():
    """`build_datasource_context` renders its own heading; the kickoff must
    not add a second one on top of it."""
    catalog = DatasourceCatalog(
        connections=(
            CatalogConnection(
                slug="postgres-7e8971c3", engine="postgres", engine_name="PostgreSQL",
                label="prod-db", block="\n### Slug: `postgres-7e8971c3` — Label: prod-db",
            ),
        ),
        notes={},
    )
    kickoff = build_call_kickoff(_state(datasource_catalog=catalog))
    assert "postgres-7e8971c3" in kickoff
    assert kickoff.count(DATASOURCES_HEADER) == 1
    assert "(none)" not in kickoff


def test_gathering_step_states_the_task_and_keeps_design_out():
    message = step_message(sub_tools.STEP_GATHERING, _state())
    assert "## Your task" in message
    assert "Not part of this step: functional requirements, UI, layout" in message
    assert "another agent's reading of the request" in message
    assert "## When there is no external data" in message
    # The old wording that made the model draft the brief here.
    assert "UI/UX hints" not in message
    assert "Put everything the brief needs" not in message


def test_gathering_step_defines_open_points_as_ambiguities_not_feature_ideas():
    """Seen live: both open points were features nobody asked for
    (high-score table, sound effects) — the no-new-features rule was being
    bypassed through the question list."""
    message = step_message(sub_tools.STEP_GATHERING, _state())
    assert "Not ideas for extra features" in message
    assert "one line" not in message


def test_gathering_step_does_not_turn_unused_connections_into_a_question():
    """Seen live: with `## Connected Data Sources` in the
    kickoff, the model asked the user to confirm that two databases the
    game does not need would not be used — noise in the brief and a
    negative nobody asked about in the PRD."""
    message = step_message(sub_tools.STEP_GATHERING, _state())
    assert "connected data source the request does not need is simply not used" in message
    assert "do not ask the user to confirm it" in message
    # Fourth run: banned from the questions, it resurfaced as an assumption
    # and reached the brief as a "proposal".
    assert "not list it under `assumptions` either" in message


def test_gathering_step_records_each_decision_in_one_list_only():
    """Runs 2 and 4: the same decision (difficulty levels) sat under
    `assumptions` and under `open_points`, so the brief showed it twice —
    as a proposal and as a question with the same default."""
    message = step_message(sub_tools.STEP_GATHERING, _state())
    assert "Every decision is recorded once" in message
    assert "never in both lists" in message


def test_gathering_step_names_the_structured_fields():
    message = step_message(sub_tools.STEP_GATHERING, _state())
    for field_name in ("`data_findings`", "`assumptions`"):
        assert field_name in message


def test_finish_gathering_schema_describes_the_fields_the_brief_reads():
    # The gathering instruction no longer names `constraints` and
    # `open_points`, so the schema is the only place the model learns them.
    properties = sub_tools.FINISH_GATHERING_SCHEMA["input_schema"]["properties"]
    for field_name in ("constraints", "open_points", "assumptions", "data_findings"):
        assert properties[field_name]["description"].strip()


def test_gathering_step_names_the_language_instead_of_pointing_at_the_request():
    """Seen live: with an all-English request and English attachments,
    "write in the language of the user request" made the gathering notes
    come back in Spanish (and Russian on replays), and the brief and the PRD
    followed them. The step names the language the calling agent stated."""
    message = step_message(sub_tools.STEP_GATHERING, _state(user_language="English"))
    assert "User language: English. Write everything meant for the user" in message
    assert "in English, even where earlier messages use another language" in message
    lowered = message.lower()
    assert "in the language of" not in lowered
    assert "same language as" not in lowered


def test_every_document_step_header_names_the_user_language():
    state = _state(user_language="Russian")
    for step in (
        sub_tools.STEP_GATHERING,
        sub_tools.STEP_DRAFT_BRIEF,
        sub_tools.STEP_REDRAW_BRIEF,
        sub_tools.STEP_WRITE_PRD,
    ):
        assert "User language: Russian." in step_message(step, state), step


def test_step_header_falls_back_to_a_named_language_when_none_was_stated():
    """A direct caller (bench, tests) may name no language. The fallback is a
    concrete name: "the language of the user request" is the wording that
    made the model pick an unrelated language."""
    for step in (sub_tools.STEP_GATHERING, sub_tools.STEP_WRITE_PRD):
        message = step_message(step, _state())
        assert "User language: English." in message, step
        assert "language of the user request" not in message.lower(), step


def test_restored_context_carries_assumptions_and_open_points():
    state = _state(
        assumptions=["dark theme (agent's addition)"],
        open_points=["count cancelled orders?"],
    )
    text = restored_context(state)
    assert "## Assumptions recorded earlier" in text
    assert "dark theme (agent's addition)" in text
    assert "## Open points recorded earlier" in text
    assert "count cancelled orders?" in text


def test_restored_context_labels_the_brief_as_shown_not_agreed():
    text = restored_context(_state(brief="## Goal\nA clock."))
    assert "## Brief shown earlier" in text
    assert "agreed" not in text


def test_restored_context_omits_empty_assumption_sections():
    text = restored_context(_state())
    assert "Assumptions recorded earlier" not in text
    assert "Open points recorded earlier" not in text


# ── scratchpads the calling agent already ran ───────────────────────────────

def test_the_kickoff_lists_the_pads_to_reuse_only_when_there_are_any():
    """Seen live: `known_data` never named the pad, the
    step guessed a new name, the single-scratchpad guard refused it and a
    round was lost. The kickoff now names the pads; with none there is
    nothing to say, and no guard to run into."""
    section = render_scratchpads_context([("rentals_app", 4, "Key metrics")])
    kickoff = build_call_kickoff(_state(scratchpads_context=section))
    assert SCRATCHPADS_HEADER in kickoff
    assert "- `rentals_app` — 4 cells, last: Key metrics" in kickoff
    assert kickoff.index("## Known data") < kickoff.index(SCRATCHPADS_HEADER) < kickoff.index("## User preferences")
    assert SCRATCHPADS_HEADER not in build_call_kickoff(_state())
    assert render_scratchpads_context([]) == ""


def test_the_pads_section_names_the_guard_and_the_gathering_step_points_at_it():
    section = render_scratchpads_context([("a", 1, ""), ("b", 0, "ignored")])
    assert "- `a` — 1 cell\n" in section
    assert "- `b` — from an earlier turn" in section
    assert "confirm_new_scratchpad=true" in section
    assert SCRATCHPADS_HEADER in step_message("gathering", _state())


def test_the_pads_context_comes_from_where_the_guard_looks():
    """Same two sources as the single-scratchpad guard, so the list is
    exactly what a new name would be refused against; a pad only the
    manager loaded (the backend launcher's) is not the agent's."""
    from types import SimpleNamespace as N

    session = N(
        _agent_scratchpad_names={"rentals_app"},
        _scratchpads=N(
            agent_pads=lambda: {"old_pad"},
            pads={
                "rentals_app": N(cells=[N(description="Inspect"), N(description="")]),
                "launcher-slug": N(cells=[N(description="system")]),
            },
        ),
    )
    text = engine._scratchpads_context(session)
    assert "- `rentals_app` — 2 cells, last: Inspect" in text
    assert "- `old_pad` — from an earlier turn" in text
    assert "launcher-slug" not in text
    assert engine._scratchpads_context(N()) == ""
    assert engine._scratchpads_context(N(_agent_scratchpad_names=set(), _scratchpads=None)) == ""


def test_gathering_in_act_first_fetches_the_data_and_asks_nothing_extra():
    message = step_message(sub_tools.STEP_GATHERING, _state(act_first=True))
    assert "observed-data.json" in message
    assert "Ask only when the answer changes the artifact type" not in message


def test_gathering_keeps_the_confirm_rule_by_default():
    message = step_message(sub_tools.STEP_GATHERING, _state())
    assert "Ask only when the answer changes the artifact type" in message
    assert "no reasonable assumption" not in message


def test_act_first_gives_gathering_the_questions_reserved_for_the_brief():
    from anton.core.tools.generate_artifact.state import gathering_question_budget

    session = SimpleNamespace(question_count=0)
    assert gathering_question_budget(session) == 5
    assert gathering_question_budget(session, act_first=True) == 8
    message = step_message(sub_tools.STEP_GATHERING, _state(act_first=True))
    assert "Questions you may still ask the user: 8" in message


def test_brief_steps_use_the_act_first_variants():
    state = _state(act_first=True)
    draft = step_message(sub_tools.STEP_DRAFT_BRIEF, state)
    redraw = step_message(sub_tools.STEP_REDRAW_BRIEF, state)
    assert "- Assumptions — one line per" in draft
    assert "seen the brief or the finished artifact" in redraw
    assert "leaves Assumptions" in redraw
    assert "finish_gathering" in redraw


def test_brief_steps_keep_the_confirm_variants_by_default():
    state = _state()
    assert "- Proposals — one line per" in step_message(sub_tools.STEP_DRAFT_BRIEF, state)
    assert "has already seen a brief" in step_message(sub_tools.STEP_REDRAW_BRIEF, state)


def test_the_pipeline_prompt_does_not_promise_a_confirmation():
    """The system prompt is shared by both modes; in act-first nothing is
    confirmed, so it must not say the brief is."""
    text = build_pipeline_system_prompt(_state())
    assert "for confirmation" not in text
    assert "the user agreed to" not in text
    assert "`draft_brief` — a short brief shown to the user" in text


def test_call_kickoff_names_the_known_data_section_as_the_rules_quote_it():
    from anton.core.tools.generate_artifact.prompts import KNOWN_DATA_HEADER

    assert f"{KNOWN_DATA_HEADER}\n" in build_call_kickoff(_state())


def test_the_rules_let_known_data_verify_a_source_and_drop_the_old_rule():
    from anton.core.tools.generate_artifact.discovery import prompts as discovery_prompts
    from anton.core.tools.generate_artifact.prompts import KNOWN_DATA_HEADER

    template = discovery_prompts._GATHERING_TEMPLATE
    assert "verified only if you ran code" not in template
    assert 'verified_by: "known_data"' in template
    assert KNOWN_DATA_HEADER.removeprefix("## ") in template
    assert "without the values does not count" in template


def test_the_finish_gathering_schema_mentions_the_known_data_mark():
    from anton.core.tools.generate_artifact.discovery.sub_tools import FINISH_GATHERING_SCHEMA

    props = FINISH_GATHERING_SCHEMA["input_schema"]["properties"]
    assert "has had no code run against it" not in props["data_sources"]["description"]
    assert "is not verified" in props["data_sources"]["description"]
    verified_by = props["data_findings"]["items"]["properties"]["verified_by"]["description"]
    assert "`known_data`" in verified_by


def test_the_redraw_asks_for_the_known_data_mark():
    from anton.core.tools.generate_artifact.discovery import prompts as discovery_prompts

    assert "data_findings" in discovery_prompts._REDRAW_RESTATE
    assert 'verified_by: "known_data"' in discovery_prompts._REDRAW_RESTATE


# ── Write approval: the page builder's cells only read ──────────────────────
#
# With write approval on, the write gate refuses a builder cell that would
# need a card, and the act-first gathering says so. With it off, which every
# hosted and desktop build runs with, the text is the one before the change.

# The act-first gathering instruction before the read-only change, byte for byte.
_ACT_FIRST_GATHERING = (
    "Gather the evidence needed to build the ORIGINAL user request. Use the connected source's documented API "
    "and credentials from the catalog. Reuse an existing scratchpad when present. Fetch ALL records/fields "
    "needed for the views, not just a schema sample or head(). Compute exact requested aggregates with Python, "
    "also when their inputs come from the known data; never type a derived figure as a literal. "
    "Save the complete relevant rows and exact calculated figures as canonical observed-data.json in the "
    "artifact folder, with units, filters and time scope; print only a short manifest. Do not print "
    "credentials. Batch independent queries in one cell when practical. A row count or summary does not "
    "substitute for records the page must display. Check for truncation; retrieve the remaining records or "
    "report the gap. Once the required data is observed, immediately call finish_gathering and declare the "
    "type and sources. Do not draft a brief, PRD, design or implementation plan. Do not add requirements or "
    "ask for preferences the request does not need. For a backend that must query data at runtime, verify its "
    "access with a real sample and finish."
)


def _write_gated(**over) -> GenState:
    from anton.core.utils.scratchpad import WriteGate

    # A fullstack type takes the gathering text without one-call static completion.
    return _state(act_first=True, artifact_type="fullstack-stateless-app",
                  session=SimpleNamespace(question_count=0, _write_gate=WriteGate()), **over)


def test_with_write_approval_off_the_act_first_gathering_is_unchanged():
    from anton.core.tools.generate_artifact.discovery.prompts import _gathering_instruction
    from anton.core.tools.generate_artifact.prompts import READ_ONLY_CELLS

    assert _gathering_instruction(True) == _ACT_FIRST_GATHERING
    message = step_message(sub_tools.STEP_GATHERING, _state(act_first=True, artifact_type="fullstack-stateless-app"))
    assert _ACT_FIRST_GATHERING in message
    assert READ_ONLY_CELLS not in message and "verified_by: \"known_data\"` for that source" not in message


def test_with_write_approval_on_the_act_first_gathering_says_its_cells_only_read():
    from anton.core.tools.generate_artifact.discovery.prompts import _gathering_instruction
    from anton.core.tools.generate_artifact.prompts import KNOWN_DATA_HEADER, READ_ONLY_CELLS

    assert READ_ONLY_CELLS == "Your cells only read: a cell that would need the user's approval does not run."
    read_only = _gathering_instruction(True, read_only=True)
    assert read_only == _ACT_FIRST_GATHERING.replace(
        "when present. Fetch ALL",
        "when present. " + READ_ONLY_CELLS + " For an `html-app` whose rows or values are already under `"
        + KNOWN_DATA_HEADER + "`, record `verified_by: \"known_data\"` for that source instead of fetching it "
        "again. Otherwise, fetch ALL",
    )
    assert read_only in step_message(sub_tools.STEP_GATHERING, _write_gated())


def test_only_a_write_gated_fetch_prompt_says_its_cells_only_read(tmp_path):
    from anton.core.tools.generate_artifact.prompts import READ_ONLY_CELLS, build_fetch_data_system_prompt

    on = build_fetch_data_system_prompt(tmp_path, read_only=True)
    off = build_fetch_data_system_prompt(tmp_path)
    assert "Do NOT write any artifact files. " + READ_ONLY_CELLS + "\n\nFetch ONLY WHAT IS MISSING." in on
    assert READ_ONLY_CELLS not in off
    assert on.replace(" " + READ_ONLY_CELLS, "") == off


def test_the_builders_scratchpad_actions_leave_out_reset_and_remove(tmp_path):
    """The page builder never resets or removes a scratchpad, whatever the
    setting (`handle_scratchpad`), so its prompt doesn't offer either."""
    from anton.core.tools.generate_artifact.prompts import build_fetch_data_system_prompt

    prompt = build_fetch_data_system_prompt(tmp_path)
    tools = prompt[prompt.index("ALWAYS-AVAILABLE TOOLS:"):prompt.index("SCRATCHPAD DISCIPLINE")]
    assert "(`exec`, `view`, `dump`, `install`)" in tools
    assert "`reset`" not in tools and "`remove`" not in tools
