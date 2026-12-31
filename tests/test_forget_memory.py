"""The forget tool: removing saved memory from chat.

In-process (desktop, self-hosted) the tool deletes the entries it matches and
drops the conversation's memory pin. On a cloud turn it deletes nothing: the
cortex records each matched entry for cowork to remove after the turn. A
requested line (normalize_prompt_line) names an entry when it equals the
entry's text in the form cowork-server compares too (normalize_entry_text).
"""

from __future__ import annotations

import json
import logging
import os
import re
from unittest.mock import AsyncMock, MagicMock

import pytest

from anton.core.llm.identity import DeploymentIdentity
from anton.core.memory import hippocampus
from anton.diagnostics import make_formatter
from anton.core.memory.cortex import Cortex, ForgetRequest
from anton.core.memory.hippocampus import Hippocampus, normalize_entry_text, normalize_prompt_line
from anton.core.session import ChatSession, ChatSessionConfig
from anton.core.tools.tool_handlers import handle_forget, handle_memorize
from anton.workspace import Workspace

from tests.test_cloud_turn_session import (
    _MEMORY,
    _mock_llm,
    _real_cloud_session,
    memory_dir,  # noqa: F401 - pytest discovers the imported fixture in this module
)

CONV = "0f4a7c9e-0000-4000-8000-00000000f001"
OTHER_CONV = "0f4a7c9e-0000-4000-8000-00000000f002"

TEAL = "Always use teal (#008080) for chart bars"


@pytest.fixture()
def memory_dirs(tmp_path):
    global_dir, project_dir = tmp_path / "global", tmp_path / "project"
    global_dir.mkdir()
    project_dir.mkdir()
    return global_dir, project_dir


def _session(tmp_path, memory_dirs, session_id=CONV, mode="autopilot", **config) -> ChatSession:
    """One in-process host turn: a real Cortex over real directories."""
    global_dir, project_dir = memory_dirs
    ws = Workspace(tmp_path / "ws")
    ws.initialize()
    return ChatSession(ChatSessionConfig(
        llm_client=_mock_llm(),
        workspace=ws,
        session_id=session_id,
        cortex=Cortex(global_hc=Hippocampus(global_dir), project_hc=Hippocampus(project_dir),
                      mode=mode, llm_client=_mock_llm()),
        **config,
    ))


def _save(memory_dirs):
    """A rule, a lesson and a profile fact in the global tier, and a rule in the project's."""
    global_dir, project_dir = memory_dirs
    (global_dir / "rules.md").write_text(f"# Rules\n\n## Always\n- {TEAL}\n- Answer in English\n")
    (global_dir / "lessons.md").write_text(
        "# Lessons\n- CoinGecko rate-limits at 50/min <!-- topic:api-coingecko ts:2026-11-01 -->\n"
        "- Orders are partitioned by month <!-- ts:2026-11-01 -->\n"
    )
    (global_dir / "profile.md").write_text("# Profile\n- Name: Ada\n- Timezone: PST\n")
    (project_dir / "rules.md").write_text("# Rules\n\n## Never\n- Never show salaries\n")


def _files(memory_dirs) -> dict[str, str]:
    return {
        f"{tier.name}/{path.name}": path.read_text()
        for tier in memory_dirs for path in sorted(tier.glob("*.md"))
    }


async def test_failed_locked_profile_read_preserves_every_fact(tmp_path, memory_dirs, monkeypatch):
    _save(memory_dirs)
    session = _session(tmp_path, memory_dirs)
    profile = memory_dirs[0] / "profile.md"
    before = profile.read_bytes()
    read_text = hippocampus._read_slot
    profile_reads = 0

    def fail_on_locked_read(path, *args, **kwargs):
        nonlocal profile_reads
        if path == profile:
            profile_reads += 1
            if profile_reads == 2:
                raise OSError("temporarily unreadable")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(hippocampus, "_read_slot", fail_on_locked_read)
    result = await handle_forget(session, {"entries": [{"text": "Name: Ada", "scope": "global"}]})

    assert not result.ok
    assert result.reason == "store_unavailable"
    assert "Could not remove" in result.content
    assert profile.read_bytes() == before


async def test_shared_store_keeps_its_provenance_without_branding(tmp_path, memory_dirs):
    _save(memory_dirs)
    session = _session(tmp_path, memory_dirs, learned_memory_scope="shared")
    await session._build_system_prompt("Build a page")
    preferences = session.recalled_preferences()

    assert "Learned memory is shared across people" in preferences
    assert "## Shared Memory — Identity" in preferences
    assert "Name: Ada" in preferences
    assert "Your Memory" not in preferences


@pytest.mark.parametrize("cloud", [False, True])
async def test_removal_record_counts_the_result_without_the_text(tmp_path, memory_dirs, memory_dir, monkeypatch, caplog, cloud):
    memory = {"global": {"profile": "# Profile\n- Name: Ada\n- Timezone: PST\n"}}
    if cloud:
        session = _real_cloud_session(tmp_path, monkeypatch, memory=memory)
    else:
        _save(memory_dirs)
        session = _session(tmp_path, memory_dirs)
    caplog.set_level(logging.INFO, logger="anton.core.tools.tool_handlers")
    result = await handle_forget(session, {"entries": [
        {"text": "Name: Ada", "scope": "global"}, {"text": "Timezone: PST", "scope": "global"},
    ]})

    assert result.ok
    records = [r for r in caplog.records if getattr(r, "event", None) == "memory_forget"]
    assert [(r.action, r.tier, r.slot, r.count) for r in records] == [
        ("requested" if cloud else "removed", "global", "profile", 2)
    ]
    assert "Ada" not in repr(records[0].__dict__) and "PST" not in repr(records[0].__dict__)
    monkeypatch.setenv("LOG_FORMAT", "json")
    rendered = make_formatter().format(records[0])
    assert "Ada" not in rendered and "PST" not in rendered
    event = json.loads(rendered)
    assert {k: event[k] for k in ("event", "action", "tier", "slot", "count")} == {
        "event": "memory_forget", "action": "requested" if cloud else "removed",
        "tier": "global", "slot": "profile", "count": 2,
    }


def test_forget_log_rejects_unknown_labels_and_text_in_count(monkeypatch):
    monkeypatch.setenv("LOG_FORMAT", "json")
    record = logging.makeLogRecord(dict(
        name="anton.core.tools.tool_handlers", levelno=logging.INFO, msg="memory forget %s", args=(TEAL,),
        event="memory_forget", action=TEAL, tier=TEAL, slot=TEAL, count=TEAL,
    ))
    assert TEAL not in make_formatter().format(record)


@pytest.mark.parametrize("forget_first", [False, True])
async def test_project_preference_retry_and_forget_stay_in_one_project(tmp_path, memory_dirs, forget_first):
    session = _session(tmp_path, memory_dirs)
    global_hc, project_hc = session._cortex.global_hc, session._cortex.project_hc
    invalid = await handle_memorize(session, {"entries": [{"kind": "profile", "scope": "project", "text": TEAL}]})
    assert not invalid.ok and invalid.reason == "invalid_type"
    assert "retry with kind='always' and scope='project'" in invalid.content
    assert "'for my later chats' or across all projects" in invalid.content
    assert "scope='global' unless limited to this project" in invalid.content
    assert "scope='global' only for personal identity facts" in invalid.content
    await session.settle_memory_writes()
    assert not global_hc.get_identities() and not project_hc.get_rules()

    siblings = await handle_memorize(session, {"entries": [
        {"kind": "profile", "scope": "global", "text": "Name: Ada"},
        {"kind": "profile", "text": "Timezone: PST"},
        {"kind": "profile", "scope": "team", "text": "Unscoped identity"},
        {"kind": "when", "scope": "team", "text": "Use EUR for invoices"},
    ]})
    assert siblings.ok and "Not saved: 'Unscoped identity'" in siblings.content
    save = {"entries": [{"text": TEAL, "kind": "always", "scope": "project"}]}
    forget = {"entries": [{"text": TEAL, "scope": "project"}]}
    if forget_first:
        await handle_memorize(session, save)
        assert (await handle_forget(session, forget)).ok
    assert (await handle_memorize(session, save)).ok
    await session.settle_memory_writes()

    assert TEAL in {entry.text for entry in project_hc.get_rules()}
    await session._build_system_prompt("Build a chart")
    assert TEAL in session.recalled_preferences()
    other = _session(tmp_path, (memory_dirs[0], tmp_path / "other"), session_id=OTHER_CONV)
    await other._build_system_prompt("Build a chart")
    assert TEAL not in other.recalled_preferences()

    if not forget_first:
        assert (await handle_forget(session, forget)).ok
    rules = {entry.text for entry in project_hc.get_rules()}
    assert (TEAL in rules) == forget_first
    assert "Use EUR for invoices" not in rules
    assert "Use EUR for invoices" in siblings.content
    assert {entry.text for entry in global_hc.get_identities()} == {"Name: Ada", "Timezone: PST"}
    assert not global_hc.get_rules() and not project_hc.get_identities()


@pytest.mark.parametrize("forget_first", [False, True])
async def test_cloud_project_preference_retry_and_forget_keep_the_requested_tier(
    tmp_path, monkeypatch, memory_dir, forget_first,
):
    from anton.cloud_turn.session import drain_pending_forget, drain_pending_memory

    session = _real_cloud_session(tmp_path, monkeypatch, memory={"project": {"rules": f"## Always\n- {TEAL}"}})
    result = await handle_memorize(session, {"entries": [
        {"text": TEAL, "kind": "profile", "scope": "project"},
        {"text": "Name: Ada", "kind": "profile", "scope": "global"},
        {"text": "Timezone: PST", "kind": "profile"},
    ]})
    assert result.ok and f"Not saved: {TEAL!r}" in result.content
    assert "retry with kind='always' and scope='project'" in result.content
    save = {"entries": [{"text": TEAL, "kind": "always", "scope": "project"}]}
    forget = {"entries": [{"text": TEAL, "scope": "project"}]}
    if forget_first:
        assert (await handle_forget(session, forget)).ok
        assert (await handle_memorize(session, save)).ok
    else:
        assert (await handle_memorize(session, save)).ok
        assert (await handle_forget(session, forget)).ok

    await session.settle_memory_writes()
    expected = [("Name: Ada", "profile", "global"), ("Timezone: PST", "profile", "global")]
    if forget_first:
        expected.append((TEAL, "always", "project"))
    assert [(e["text"], e["kind"], e["scope"]) for e in drain_pending_memory(session)] == expected
    assert drain_pending_forget(session) == [{"text": normalize_entry_text(TEAL), "scope": "project"}]


@pytest.mark.parametrize("seeded", [False, True])
@pytest.mark.parametrize("forget_first", [False, True])
async def test_cloud_memory_applies_the_last_action_for_each_tier(
    tmp_path, monkeypatch, memory_dir, seeded, forget_first,
):
    from anton.cloud_turn.session import drain_pending_forget, drain_pending_memory

    memory = {"global": {"rules": f"# Rules\n## Always\n- {TEAL}\n"}} if seeded else {}
    session = _real_cloud_session(tmp_path, monkeypatch, memory=memory)
    save = {"entries": [{"text": TEAL, "kind": "always", "scope": scope} for scope in ("global", "project")]}
    forget = {"entries": [{"text": TEAL, "scope": "global"}]}
    if forget_first:
        result = await handle_forget(session, forget)
        await handle_memorize(session, save)
    else:
        await handle_memorize(session, save)
        result = await handle_forget(session, forget)

    await session.settle_memory_writes()
    assert result.ok == (seeded or not forget_first)
    if not forget_first:
        assert "Cancelled saves" in result.content
        assert "Not found" not in result.content
    assert [entry["scope"] for entry in drain_pending_memory(session)] == (
        ["global", "project"] if forget_first else ["project"]
    )
    assert [entry["scope"] for entry in drain_pending_forget(session)] == (["global"] if seeded else [])


def _prompt_line(prompt: str, phrase: str) -> str:
    """The line of the system prompt that shows `phrase`, as the model reads it."""
    return next(line for line in prompt.splitlines() if phrase in line)


# ── the matching rule ────────────────────────────────────────────────────────

@pytest.mark.parametrize("line", [
    "Always use teal (#008080) for chart bars",
    "- Always use teal (#008080) for chart bars",
    "  -   always USE teal (#008080)\tfor  chart bars  ",
    "- Always use teal (#008080) for chart bars <!-- confidence:high source:user ts:2026-11-12 -->",
    "Always use teal (#008080) for chart bars.",            # a final period added
    "- Always use teal (#008080) for chart bars!",
])
def test_a_line_as_the_prompt_shows_it_names_the_entry(line):
    assert normalize_prompt_line(line) == normalize_entry_text(TEAL)
    assert normalize_entry_text(TEAL) == "always use teal (#008080) for chart bars"


@pytest.mark.parametrize("line", [
    "Always use teal",                                      # part of the line
    "Always use teal (#008080) for chart bars,",            # a comma is not sentence punctuation
    "Always use teal (#008080) for chart bars.)",           # nor is what follows the period
    "Always use teal (#008080), for chart bars",            # punctuation inside the line
    "Use teal (#008080) for chart bars",                    # reworded
    "Always use teal (#008080) for all chart bars",
])
def test_anything_else_names_nothing(line):
    assert normalize_prompt_line(line) != normalize_entry_text(TEAL)


def test_the_rule_folds_case_and_is_stable_on_its_own_output():
    assert normalize_entry_text("STRASSE") == normalize_entry_text("Straße")
    for text in (TEAL, "- Name: Ada", "İstanbul ΣΑΣ <!-- ts:2026-01-01 -->", "Note: . ?", "..."):
        once = normalize_entry_text(text)
        assert normalize_entry_text(once) == once


# The form a saved entry is compared in, case by case. cowork-server's
# tests/test_turn_memory_forget.py holds this same table (_SHARED_FORM) for
# its normalize_memory_line; change both together.
_SHARED_FORM = [
    ("  Reply   in\tSpanish <!-- confidence:high source:user ts:2026-11-12 -->  ", "reply in spanish"),
    ("Reply in Spanish\n", "reply in spanish"),
    ("Straße", "strasse"),
    ("a <!-- b --> c", "a <!-- b --> c"),                  # only a tail is metadata
    ("- Reply in Spanish", "- reply in spanish"),          # an entry's own bullet stays
    ("<!-- ts:2026-11-12 -->", ""),
    ("Preferred chart color: teal (#008080).", "preferred chart color: teal (#008080)"),
    ("Preferred chart color: teal (#008080). <!-- confidence:high source:user ts:2026-11-14 -->",
     "preferred chart color: teal (#008080)"),
    ("Preferred chart color: teal (#008080)", "preferred chart color: teal (#008080)"),
    ("Reply in Spanish!", "reply in spanish"),
    ("Reply in Spanish?", "reply in spanish"),
    ("Reply in Spanish;", "reply in spanish"),
    ("Reply in Spanish:", "reply in spanish"),
    ("Reply in Spanish ?!.. ", "reply in spanish"),        # a run of it, spaces between
    ("Use v1.2 of the API: always.", "use v1.2 of the api: always"),
    ("Reply in Spanish,", "reply in spanish,"),            # a comma stays
    ("(see the docs.)", "(see the docs.)"),                # punctuation before a bracket stays
    ("Reply in Spanish…", "reply in spanish…"),            # so does an ellipsis character
    # Stripped, a note would end the form and a second pass would drop it.
    ("Reply in Spanish <!-- x --> .", "reply in spanish <!-- x --> ."),
    ("...", "..."),                                       # only punctuation keeps it
    ("Name: Ada", "name: ada"),
]


@pytest.mark.parametrize("text, form", _SHARED_FORM)
def test_an_entry_normalizes_to_the_form_cowork_shares(text, form):
    assert normalize_entry_text(text) == form
    # cowork normalizes the form a cloud turn sends once more, so it must hold.
    assert normalize_entry_text(form) == form


# cowork-server's rule for a saved entry (normalize_memory_line in
# cowork/services/memory.py), restated here to pin anton's to it.
_COWORK_TAIL = re.compile(r"\s*<!--[^>]*-->\s*$")


def _cowork_form(text: str) -> str:
    folded = " ".join(_COWORK_TAIL.sub("", text).split()).casefold()
    stripped = folded.rstrip(".!?;: ")
    return folded if not stripped or stripped.endswith("-->") else stripped


@pytest.mark.parametrize("text, form", _SHARED_FORM)
def test_cowork_normalizes_an_entry_to_the_same_form(text, form):
    assert _cowork_form(text) == form


def test_only_the_prompts_own_list_marker_leaves_a_requested_line():
    # The prompt shows an entry saved as "- text" as "- - text".
    assert normalize_prompt_line("- - Always use teal for bars") == "- always use teal for bars"
    assert normalize_entry_text("- Always use teal for bars") == "- always use teal for bars"


# ── in-process: the entry is deleted ─────────────────────────────────────────

async def test_a_rule_a_lesson_and_a_profile_fact_are_removed_by_their_prompt_lines(tmp_path, memory_dirs):
    global_dir, _ = memory_dirs
    _save(memory_dirs)
    session = _session(tmp_path, memory_dirs)
    prompt = await session._build_system_prompt("hello")

    result = await handle_forget(session, {"entries": [
        {"text": _prompt_line(prompt, "teal"), "scope": "global"},
        {"text": _prompt_line(prompt, "CoinGecko rate-limits"), "scope": "any"},     # metadata tail and all
        {"text": _prompt_line(prompt, "Name: Ada"), "scope": "global"},
    ]})

    assert result.ok is True
    assert result.content.startswith("Removed from memory:")
    assert f'"{TEAL}" (global rule)' in result.content
    assert '"CoinGecko rate-limits at 50/min" (global lesson)' in result.content
    assert '"Name: Ada" (global profile fact)' in result.content
    assert "Not found" not in result.content

    rules = (global_dir / "rules.md").read_text()
    assert TEAL not in rules and "Answer in English" in rules
    lessons = (global_dir / "lessons.md").read_text()
    assert "CoinGecko" not in lessons and "Orders are partitioned by month" in lessons
    profile = (global_dir / "profile.md").read_text()
    assert "Name: Ada" not in profile and "Timezone: PST" in profile


async def test_a_line_that_matches_nothing_is_reported_and_nothing_is_removed(tmp_path, memory_dirs):
    _save(memory_dirs)
    before = _files(memory_dirs)
    session = _session(tmp_path, memory_dirs)
    await session._build_system_prompt("hello")
    pinned = session._memory_pin()

    result = await handle_forget(session, {"entries": [
        {"text": "my preferred chart color", "scope": "any"},
        {"text": "Always use teal", "scope": "global"},       # part of a saved line
    ]})

    assert result.ok is False
    assert result.reason == "invalid_fields"
    assert "Removed" not in result.content
    assert 'Not found, so nothing was removed' in result.content
    assert '"my preferred chart color" (scope any)' in result.content
    assert '"Always use teal" (scope global)' in result.content
    assert _files(memory_dirs) == before
    assert session._memory_pin() is pinned        # nothing removed, so the pin stays


async def test_a_mixed_call_reports_each_part(tmp_path, memory_dirs):
    _save(memory_dirs)
    session = _session(tmp_path, memory_dirs)

    result = await handle_forget(session, {"entries": [
        {"text": TEAL, "scope": "global"},
        {"text": "no such line", "scope": "any"},
        {"text": "   ", "scope": "any"},
        {"text": "Answer in English", "scope": "everywhere"},
    ]})

    assert result.ok is True
    assert f'Removed from memory:\n- "{TEAL}" (global rule)' in result.content
    assert '"no such line" (scope any)' in result.content
    assert "Skipped 2 entries: each needs a text and a scope of global, project or any." in result.content
    assert "Answer in English" in (memory_dirs[0] / "rules.md").read_text()


@pytest.mark.parametrize("scope, global_left, project_left", [
    ("project", True, False),
    ("global", False, True),
    ("any", False, False),
])
async def test_the_scope_names_the_tiers_searched(tmp_path, memory_dirs, scope, global_left, project_left):
    global_dir, project_dir = memory_dirs
    for tier in memory_dirs:
        (tier / "rules.md").write_text("# Rules\n\n## Always\n- Show amounts in EUR\n")
    session = _session(tmp_path, memory_dirs)

    result = await handle_forget(session, {"entries": [{"text": "Show amounts in EUR", "scope": scope}]})

    assert result.ok is True
    assert ("Show amounts in EUR" in (global_dir / "rules.md").read_text()) is global_left
    assert ("Show amounts in EUR" in (project_dir / "rules.md").read_text()) is project_left
    removed_tiers = {t for t in ("global", "project") if f"({t} rule)" in result.content}
    assert removed_tiers == {t for t, left in (("global", global_left), ("project", project_left)) if not left}


async def test_a_line_in_the_other_tier_is_not_found(tmp_path, memory_dirs):
    _save(memory_dirs)
    before = _files(memory_dirs)
    session = _session(tmp_path, memory_dirs)

    result = await handle_forget(session, {"entries": [{"text": "Never show salaries", "scope": "global"}]})

    assert result.ok is False
    assert '"Never show salaries" (scope global)' in result.content
    assert _files(memory_dirs) == before


async def test_two_requests_for_one_entry_both_report_it(tmp_path, memory_dirs):
    _save(memory_dirs)
    session = _session(tmp_path, memory_dirs)

    result = await handle_forget(session, {"entries": [
        {"text": TEAL, "scope": "global"},
        {"text": f"- {TEAL.upper()}", "scope": "any"},
    ]})

    assert result.ok is True
    assert result.content.count(TEAL) == 1
    assert "Not found" not in result.content


async def test_the_operators_layer_is_never_removed(tmp_path, memory_dirs):
    global_dir, project_dir = memory_dirs
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "rules.md").write_text("# Rules\n\n## Always\n- Cite the data source\n")
    ws = Workspace(tmp_path / "ws")
    ws.initialize()
    session = ChatSession(ChatSessionConfig(
        llm_client=_mock_llm(), workspace=ws, session_id=CONV,
        cortex=Cortex(global_hc=Hippocampus(global_dir), project_hc=Hippocampus(project_dir),
                      mode="autopilot", managed_hc=Hippocampus(managed)),
    ))

    result = await handle_forget(session, {"entries": [{"text": "Cite the data source", "scope": "any"}]})

    assert result.ok is False
    assert "Cite the data source" in (managed / "rules.md").read_text()


async def test_memory_mode_off_removes_nothing(tmp_path, memory_dirs):
    # "off" leaves saved memory as it is, as memorize does. A host's model
    # comparison side reads the person's own memory in this mode and must
    # never change it, and a cloud host drops a removal in this mode too.
    _save(memory_dirs)
    before = _files(memory_dirs)
    session = _session(tmp_path, memory_dirs, mode="off")
    await session._build_system_prompt("hello")
    pinned = session._memory_pin()
    recalled = session.recalled_preferences()

    result = await handle_forget(session, {"entries": [{"text": TEAL, "scope": "global"}]})

    # Tier 3, as memorize's "encoding is disabled": a configured state.
    assert isinstance(result, str)
    assert result == (
        "Saved memory is read-only in this conversation, so nothing was removed. "
        "The user can remove saved entries where the host's memory settings allow it."
    )
    assert _files(memory_dirs) == before
    assert session._memory_pin() is pinned
    assert session.recalled_preferences() == recalled


_READ_ONLY_SAVE = "Saved memory is read-only in this conversation, so nothing was saved."


@pytest.mark.parametrize(("surface", "reply"), [
    ("cli", "Memory encoding is disabled. Change memory mode via /setup to enable."),
    ("desktop", _READ_ONLY_SAVE),
    ("web", _READ_ONLY_SAVE),
    (None, _READ_ONLY_SAVE),    # the host reported no surface
])
async def test_memorize_in_memory_mode_off_points_at_setup_only_in_the_cli(
    tmp_path, memory_dirs, surface, reply,
):
    # /setup is a CLI command. A desktop or web user has no such command, and
    # on a comparison side no setting would turn saving on.
    _save(memory_dirs)
    before = _files(memory_dirs)
    session = _session(tmp_path, memory_dirs, mode="off", surface=surface)

    result = await handle_memorize(session, {"entries": [
        {"text": "Answer in French", "kind": "always", "scope": "global"},
        {"text": TEAL, "kind": "profile", "scope": "project"},
    ]})

    # Tier 3, a configured state, on every surface.
    assert result == reply
    assert _files(memory_dirs) == before


@pytest.mark.parametrize("identity", [
    DeploymentIdentity(kind="self-hosted", product_name="Cowork"),
    None,                       # a host can share memory without naming a deployment
])
async def test_shared_memory_is_not_removed_from_chat(tmp_path, memory_dirs, identity):
    # One store serves everyone on such a deployment; one person's request
    # would remove the entry for all of them.
    _save(memory_dirs)
    before = _files(memory_dirs)
    session = _session(
        tmp_path, memory_dirs, deployment_identity=identity, learned_memory_scope="shared",
    )

    result = await handle_forget(session, {"entries": [{"text": TEAL, "scope": "any"}]})

    assert result.ok is False
    assert result.reason == "access_denied"
    assert "Nothing was removed" in result.content
    assert _files(memory_dirs) == before


async def test_personal_memory_on_a_deployment_is_removed(tmp_path, memory_dirs):
    _save(memory_dirs)
    session = _session(
        tmp_path, memory_dirs,
        deployment_identity=DeploymentIdentity(kind="self-hosted", product_name="Cowork"),
        learned_memory_scope="personal",
    )

    result = await handle_forget(session, {"entries": [{"text": TEAL, "scope": "any"}]})

    assert result.ok is True
    assert TEAL not in (memory_dirs[0] / "rules.md").read_text()


# ── in-process: the conversation stops recalling it ──────────────────────────

async def test_after_a_removal_no_later_prompt_recalls_the_rule(tmp_path, memory_dirs):
    _save(memory_dirs)
    session = _session(tmp_path, memory_dirs)
    await session._build_system_prompt("hello")
    assert TEAL in session.recalled_preferences()

    result = await handle_forget(session, {"entries": [{"text": TEAL, "scope": "global"}]})
    assert result.ok is True

    # This turn's page build no longer gets it, though the turn's prompt is built.
    assert TEAL not in session.recalled_preferences()
    assert "Answer in English" in session.recalled_preferences()

    # The conversation's next turn builds its prompt again instead of reusing the pin.
    next_turn = _session(tmp_path, memory_dirs)
    prompt = await next_turn._build_system_prompt("chart my sales")
    assert TEAL not in prompt
    assert TEAL not in next_turn.recalled_preferences()
    assert "Answer in English" in next_turn.recalled_preferences()

    # And a new conversation starts without it.
    other = _session(tmp_path, memory_dirs, session_id=OTHER_CONV)
    await other._build_system_prompt("chart my sales")
    assert TEAL not in other.recalled_preferences()
    assert "Answer in English" in other.recalled_preferences()


_COLOR = "Preferred chart color: teal (#008080)."


async def test_forgetting_the_last_profile_fact_leaves_nothing_recalled(tmp_path, memory_dirs):
    """profile.md keeps its "# Profile" heading after its last fact goes, and
    that heading alone recalls nothing. A page build handed it read the
    recalled-preferences framing over an empty profile."""
    global_dir, _ = memory_dirs
    (global_dir / "profile.md").write_text(f"# Profile\n- {_COLOR}\n")
    session = _session(tmp_path, memory_dirs)
    await session._build_system_prompt("hello")
    assert session.recalled_preferences() == f"## Your Memory — Identity\n# Profile\n- {_COLOR}"

    result = await handle_forget(session, {"entries": [{"text": _COLOR, "scope": "global"}]})

    assert result.ok is True
    assert (global_dir / "profile.md").read_text().strip() == "# Profile"
    # This turn's page build gets nothing, and neither does a new conversation's.
    assert session.recalled_preferences() == ""
    other = _session(tmp_path, memory_dirs, session_id=OTHER_CONV)
    prompt = await other._build_system_prompt("chart my sales")
    assert other.recalled_preferences() == ""
    assert "## Your Memory — Identity" not in prompt


async def test_forgetting_a_tiers_last_rule_drops_its_section_and_keeps_the_rest_as_it_was(
    tmp_path, memory_dirs,
):
    global_dir, project_dir = memory_dirs
    (global_dir / "profile.md").write_text("# Profile\n- Name: Ada\n")
    (global_dir / "rules.md").write_text(f"# Rules\n\n## Always\n- {TEAL}\n")
    (project_dir / "rules.md").write_text("# Rules\n\n## Never\n- Never show salaries\n")
    session = _session(tmp_path, memory_dirs)
    await session._build_system_prompt("hello")
    identity = "## Your Memory — Identity\n# Profile\n- Name: Ada"
    project = "## Your Memory — Project Rules\n## Never\n- Never show salaries"
    assert session.recalled_preferences() == (
        f"{identity}\n\n## Your Memory — Global Rules\n## Always\n- {TEAL}\n\n{project}"
    )

    result = await handle_forget(session, {"entries": [{"text": TEAL, "scope": "global"}]})

    assert result.ok is True
    assert session.recalled_preferences() == f"{identity}\n\n{project}"


async def test_forgetting_the_last_tiers_last_rule_drops_its_section_and_the_trailing_gap(
    tmp_path, memory_dirs,
):
    global_dir, project_dir = memory_dirs
    (global_dir / "profile.md").write_text("# Profile\n- Name: Ada\n")
    (global_dir / "rules.md").write_text(f"# Rules\n\n## Always\n- {TEAL}\n")
    (project_dir / "rules.md").write_text("# Rules\n\n## Never\n- Never show salaries\n")
    session = _session(tmp_path, memory_dirs)
    await session._build_system_prompt("hello")
    identity = "## Your Memory — Identity\n# Profile\n- Name: Ada"

    result = await handle_forget(
        session, {"entries": [{"text": "Never show salaries", "scope": "project"}]}
    )

    assert result.ok is True
    assert session.recalled_preferences() == (
        f"{identity}\n\n## Your Memory — Global Rules\n## Always\n- {TEAL}"
    )


async def test_forgetting_a_rule_kinds_last_rule_drops_its_subheading(tmp_path, memory_dirs):
    global_dir, _ = memory_dirs
    (global_dir / "rules.md").write_text(
        f"# Rules\n\n## Always\n- {TEAL}\n\n## Never\n- Never use pie charts\n\n"
        "## When\n- When asked for totals, add a sum row\n"
    )
    session = _session(tmp_path, memory_dirs)
    await session._build_system_prompt("hello")

    removed = await handle_forget(
        session,
        {"entries": [
            {"text": TEAL, "scope": "global"},
            {"text": "When asked for totals, add a sum row", "scope": "global"},
        ]},
    )

    assert removed.ok is True
    assert session.recalled_preferences() == (
        "## Your Memory — Global Rules\n## Never\n- Never use pie charts"
    )


async def test_a_removal_leaves_the_same_line_in_the_operators_and_the_other_tiers_sections(
    tmp_path, memory_dirs,
):
    """The page build keeps the operator's rule and the project's copy, which
    are still saved, though the user's global copy goes."""
    global_dir, project_dir = memory_dirs
    managed = tmp_path / "managed"
    managed.mkdir()
    line = "Never load scripts from external CDNs"
    for tier in (managed, global_dir, project_dir):
        (tier / "rules.md").write_text(f"# Rules\n\n## Never\n- {line}\n")
    ws = Workspace(tmp_path / "ws")
    ws.initialize()
    session = ChatSession(ChatSessionConfig(
        llm_client=_mock_llm(), workspace=ws, session_id=CONV,
        cortex=Cortex(global_hc=Hippocampus(global_dir), project_hc=Hippocampus(project_dir),
                      mode="autopilot", managed_hc=Hippocampus(managed), llm_client=_mock_llm()),
    ))
    await session._build_system_prompt("hello")
    assert session.recalled_preferences().count(line) == 3

    result = await handle_forget(session, {"entries": [{"text": line, "scope": "global"}]})

    assert result.ok is True
    recalled = session.recalled_preferences()
    operator, project_section = recalled.split("## Your Memory — Project Rules")
    assert line in operator
    # The global section held only that line, so it goes with it.
    assert "## Your Memory — Global Rules" not in recalled
    assert line in project_section
    assert line not in (global_dir / "rules.md").read_text()
    assert line in (managed / "rules.md").read_text()
    assert line in (project_dir / "rules.md").read_text()


async def test_an_entry_saved_with_a_bullet_is_removed_by_its_prompt_line(tmp_path, memory_dirs):
    global_dir, _ = memory_dirs
    session = _session(tmp_path, memory_dirs)
    await handle_memorize(session, {"entries": [
        {"text": "- Always use teal for bars", "kind": "always", "scope": "global"},
    ]})
    await session.settle_memory_writes()
    prompt = await session._build_system_prompt("hello")
    line = _prompt_line(prompt, "teal")
    assert line == "- - Always use teal for bars"

    result = await handle_forget(session, {"entries": [{"text": line, "scope": "global"}]})

    assert result.ok is True
    assert '"- Always use teal for bars" (global rule)' in result.content
    assert "teal" not in (global_dir / "rules.md").read_text()
    assert "teal" not in session.recalled_preferences()


@pytest.mark.parametrize("saved, kind, sent", [
    # memorize keeps the profile fact's period, and the prompt shows it, but
    # the model sent the line without it (gpt-5.6-luna, 2 of 2 tries).
    ("Preferred chart color: teal (#008080).", "profile", "Preferred chart color: teal (#008080)"),
    ("Label chart axes in English.", "always", "- Label chart axes in English"),
    # The other way: a line that adds a period still names the entry.
    ("Label chart axes in English", "always", "Label chart axes in English."),
])
async def test_a_line_that_adds_or_drops_the_final_period_removes_the_entry(
    tmp_path, memory_dirs, saved, kind, sent,
):
    global_dir, _ = memory_dirs
    session = _session(tmp_path, memory_dirs)
    await handle_memorize(session, {"entries": [{"text": saved, "kind": kind, "scope": "global"}]})
    await session.settle_memory_writes()
    prompt = await session._build_system_prompt("hello")
    assert _prompt_line(prompt, saved.split()[0]) == f"- {saved}"   # shown as saved

    result = await handle_forget(session, {"entries": [{"text": sent, "scope": "global"}]})

    assert result.ok is True
    assert f'Removed from memory:\n- "{saved}"' in result.content
    assert "Not found" not in result.content
    saved_files = "".join(path.read_text() for path in global_dir.glob("*.md"))
    assert saved.rstrip(".") not in saved_files
    assert saved.rstrip(".") not in session.recalled_preferences()


async def test_two_entries_that_differ_only_in_a_final_period_are_both_removed(tmp_path, memory_dirs):
    """They say the same thing, so a person who asks to forget it wants neither
    kept: the one left would still shape the answers. One line removes both,
    as it does two entries that differ only in case or spacing."""
    global_dir, _ = memory_dirs
    (global_dir / "rules.md").write_text(
        "# Rules\n\n## Always\n- Use teal for bars.\n- Use teal for bars\n- Answer in English\n"
    )
    session = _session(tmp_path, memory_dirs)

    result = await handle_forget(session, {"entries": [{"text": "Use teal for bars", "scope": "global"}]})

    assert result.ok is True
    assert '- "Use teal for bars." (global rule)' in result.content
    assert '- "Use teal for bars" (global rule)' in result.content
    rules = (global_dir / "rules.md").read_text()
    assert "teal" not in rules and "- Answer in English" in rules


async def test_one_call_reads_each_tier_once_and_at_most_100_entries(tmp_path, memory_dirs, monkeypatch):
    _save(memory_dirs)
    before = _files(memory_dirs)
    session = _session(tmp_path, memory_dirs)
    reads: list[Hippocampus] = []
    real_get_rules = Hippocampus.get_rules

    def counting_get_rules(self, *args, **kwargs):
        reads.append(self)
        return real_get_rules(self, *args, **kwargs)

    monkeypatch.setattr(Hippocampus, "get_rules", counting_get_rules)
    entries = [{"text": f"no such line {i}", "scope": "any"} for i in range(100)]
    entries.append({"text": TEAL, "scope": "global"})            # past the cap: never read

    result = await handle_forget(session, {"entries": entries})

    assert len(reads) == 2                                      # one read per tier
    assert result.ok is False
    assert result.content.count("(scope any)") == 100
    assert result.content.endswith(
        "Skipped 1 entry after the first 100: one call reads at most 100. "
        "Call forget again for the rest."
    )
    assert _files(memory_dirs) == before


# ── registration ─────────────────────────────────────────────────────────────

def _tool_names(session) -> set[str]:
    session._scratchpads = MagicMock(available_packages=[], pads={})
    session._build_tools()
    return {t.name for t in session.tool_registry.get_tool_defs()}


def test_forget_is_offered_with_a_cortex(tmp_path, memory_dirs):
    assert {"memorize", "forget"} <= _tool_names(_session(tmp_path, memory_dirs))


def test_forget_is_not_offered_without_a_cortex(tmp_path):
    session = ChatSession(ChatSessionConfig(llm_client=_mock_llm(), cortex=None))
    assert "forget" not in _tool_names(session)


def test_forget_is_not_offered_on_the_legacy_self_awareness_path(tmp_path):
    session = ChatSession(ChatSessionConfig(llm_client=_mock_llm(), cortex=None, self_awareness=MagicMock()))
    names = _tool_names(session)
    assert "memorize" in names and "forget" not in names


def test_the_description_names_the_cap_and_calls_a_cloud_removal_a_request():
    """A host may refuse, or never receive, a removal the tool asked for, so
    the description never tells the model that one happens."""
    from anton.core.tools.tool_defs import FORGET_TOOL
    from anton.core.tools.tool_handlers import FORGET_MAX_ENTRIES

    description = FORGET_TOOL.description
    assert f"at most {FORGET_MAX_ENTRIES} per call" in description
    # The opening sentence says what the tool does on either host.
    assert description.startswith(
        "Remove saved rules, lessons and profile facts from long-term memory, or "
        "ask the host that keeps memory to remove them."
    )
    assert "an asked-for removal is a request, not a removal" in description
    for promise in ("they happen", "will be removed", "when this turn ends"):
        assert promise not in description
    # A person on a deployment whose memory is shared or off can't remove an
    # entry on the Memories page either, so the description names no place.
    assert description.endswith(
        "The user can also remove saved memory where the host's memory settings allow it."
    )


# ── cloud: recorded for cowork, nothing deleted in the pod ───────────────────

async def test_a_cloud_turn_records_the_request_and_deletes_nothing(tmp_path, monkeypatch, memory_dir):
    from anton.cloud_turn.session import drain_pending_forget

    session = _real_cloud_session(tmp_path, monkeypatch, memory=_MEMORY)
    before = {p.name: p.read_text() for p in sorted((memory_dir / "global").iterdir())}

    result = await handle_forget(session, {"entries": [
        {"text": "-   reply in SPANISH", "scope": "global"},
        {"text": "Name: Zoran", "scope": "any"},
        {"text": "my favorite color", "scope": "any"},
    ]})

    assert result.ok is True
    assert "Removed" not in result.content
    # cowork removes these after the turn and may refuse one, so the reply
    # says the removal is asked for, not done.
    assert result.content.startswith(
        "Asked the host to remove these; it decides after this turn, and none is "
        'removed now:\n- "Reply in Spanish" (global rule)\n'
        '- "Name: Zoran" (global profile fact)\n'
        "The host keeps an entry this user may not change, such as a project entry "
        "another member saved; only that member or an organization admin can "
        "remove it, on the Memories page. Tell the user you asked for the removal, "
        "not that it is done."
    )
    for promise in ("will be removed", "when this turn ends", "not removed yet", "an entry goes"):
        assert promise not in result.content.lower()
    assert '"my favorite color" (scope any)' in result.content
    # Nothing persisted pod-side: the staged copies are untouched.
    assert {p.name: p.read_text() for p in sorted((memory_dir / "global").iterdir())} == before

    # Each matched entry in cowork's form, scoped to the tier it was found in;
    # a request that named nothing is not sent.
    assert drain_pending_forget(session) == [
        {"text": "reply in spanish", "scope": "global"},
        {"text": "name: zoran", "scope": "global"},
    ]
    assert drain_pending_forget(session) == []     # cleared: no double-apply


@pytest.mark.parametrize("compacted", [False, True])
async def test_a_cloud_prompt_built_again_in_the_turn_still_leaves_the_line_out(
    tmp_path, monkeypatch, memory_dir, compacted,
):
    """A retried model call builds the prompt again: from the pin, or after a
    compaction from the copies the pod read. Both still hold the line, since
    the host removes it only after the turn, so a page built later in the turn
    must still not get it."""
    memory = {"global": {"rules": f"## Always\n- {TEAL}\n- Answer in English"}, "project": {}}
    session = _real_cloud_session(tmp_path, monkeypatch, memory=memory)
    await session._build_system_prompt("chart my sales")
    assert TEAL in session.recalled_preferences()

    result = await handle_forget(session, {"entries": [{"text": TEAL, "scope": "global"}]})
    assert result.ok is True
    assert TEAL not in session.recalled_preferences()

    if compacted:
        session._drop_memory_pin()      # what a compaction does to the pin
    await session._build_system_prompt("chart my sales")

    assert TEAL not in session.recalled_preferences()
    assert "Answer in English" in session.recalled_preferences()


async def test_a_cloud_turn_recalls_nothing_from_a_profile_left_with_its_heading(
    tmp_path, monkeypatch, memory_dir,
):
    """After the host removes the last profile fact, the profile it sends the
    next turn is its heading alone."""
    memory = {"global": {"profile": "# Profile\n\n", "rules": "## Always\n- Answer in English"}}
    session = _real_cloud_session(tmp_path, monkeypatch, memory=memory)

    prompt = await session._build_system_prompt("chart my sales")

    assert "Identity" not in session.recalled_preferences()
    assert "## Your Memory — Identity" not in prompt
    assert "- Answer in English" in session.recalled_preferences()


async def test_a_cloud_forget_of_the_last_profile_fact_leaves_nothing_recalled(
    tmp_path, monkeypatch, memory_dir,
):
    memory = {"global": {"profile": f"# Profile\n- {_COLOR}"}, "project": {}}
    session = _real_cloud_session(tmp_path, monkeypatch, memory=memory)
    await session._build_system_prompt("chart my sales")
    assert _COLOR in session.recalled_preferences()

    result = await handle_forget(session, {"entries": [{"text": _COLOR, "scope": "global"}]})

    assert result.ok is True
    assert session.recalled_preferences() == ""


async def test_a_cloud_request_named_twice_is_sent_once(tmp_path, monkeypatch, memory_dir):
    from anton.cloud_turn.session import drain_pending_forget

    session = _real_cloud_session(tmp_path, monkeypatch, memory=_MEMORY)
    for text in ("Reply in Spanish", "- reply in spanish"):
        await handle_forget(session, {"entries": [{"text": text, "scope": "global"}]})

    assert drain_pending_forget(session) == [{"text": "reply in spanish", "scope": "global"}]


async def test_a_cloud_turn_that_matched_nothing_sends_nothing(tmp_path, monkeypatch, memory_dir):
    from anton.cloud_turn.session import drain_pending_forget

    session = _real_cloud_session(tmp_path, monkeypatch, memory=_MEMORY)
    result = await handle_forget(session, {"entries": [{"text": "Reply in Spanish", "scope": "project"}]})

    assert result.ok is False
    assert drain_pending_forget(session) == []


async def test_a_cloud_move_to_another_tier_removes_only_the_tier_it_was_found_in(
    tmp_path, monkeypatch, memory_dir,
):
    """forget with scope any plus memorize of the same line to global: cowork
    must remove the project rule and keep the global one the turn saves."""
    from anton.cloud_turn.session import drain_pending_forget, drain_pending_memory

    memory = {"global": {}, "project": {"rules": "## Always\n- Show amounts in EUR"}}
    session = _real_cloud_session(tmp_path, monkeypatch, memory=memory)

    forgot = await handle_forget(session, {"entries": [{"text": "- Show amounts in EUR", "scope": "any"}]})
    saved = await handle_memorize(session, {"entries": [
        {"text": "Show amounts in EUR", "kind": "always", "scope": "global"},
    ]})
    await session.settle_memory_writes()

    assert forgot.ok is True and saved.ok is True
    assert '"Show amounts in EUR" (project rule)' in forgot.content
    assert drain_pending_forget(session) == [{"text": "show amounts in eur", "scope": "project"}]
    assert [(e["text"], e["scope"]) for e in drain_pending_memory(session)] == [
        ("Show amounts in EUR", "global"),
    ]


@pytest.mark.parametrize("unsupported", [False, True])
async def test_cloud_profile_removal_leaves_identical_project_rule(tmp_path, monkeypatch, memory_dir, unsupported):
    from anton.cloud_turn.session import drain_pending_forget

    memory = {
        "global": {"profile": "# Profile\n- Charts: teal"},
        "project": {"rules": "## Always\n- Charts: teal"},
    }
    if unsupported:
        memory["project"]["profile"] = "# Profile\n- Charts: teal\n- Extra: unsupported"
    session = _real_cloud_session(tmp_path, monkeypatch, memory=memory)
    prompt = await session._build_system_prompt("Chart sales")
    assert "Extra: unsupported" not in prompt
    result = await handle_forget(session, {"entries": [{"text": "Charts: teal", "scope": "global"}]})
    assert result.ok is True
    assert drain_pending_forget(session) == [{"text": "charts: teal", "scope": "global"}]
    assert session.recalled_preferences().count("Charts: teal") == 1


async def test_a_cloud_entry_saved_with_a_bullet_is_sent_in_coworks_form(tmp_path, monkeypatch, memory_dir):
    """An entry whose own text starts with "- " keeps it in the form cowork
    compares, so cowork removes the entry anton reported."""
    from anton.cloud_turn.session import drain_pending_forget

    memory = {"global": {"rules": "## Always\n- - Always use teal for bars"}, "project": {}}
    session = _real_cloud_session(tmp_path, monkeypatch, memory=memory)
    entry = Hippocampus(memory_dir / "global").get_rules()[0]
    assert entry.text == "- Always use teal for bars"

    # One bullet short of the prompt's line names nothing, so nothing is sent.
    missed = await handle_forget(session, {"entries": [{"text": "- Always use teal for bars", "scope": "global"}]})
    assert missed.ok is False
    assert drain_pending_forget(session) == []

    result = await handle_forget(session, {"entries": [{"text": "- - Always use teal for bars", "scope": "global"}]})

    assert result.ok is True
    sent = drain_pending_forget(session)
    assert sent == [{"text": "- always use teal for bars", "scope": "global"}]
    assert sent[0]["text"] == _cowork_form(entry.text)


async def test_a_cloud_profile_fact_with_a_period_is_asked_for_by_its_line_without_it(
    tmp_path, monkeypatch, memory_dir,
):
    """The cloud turns the live check ran: the model dropped the period, the
    pod matched nothing, and no removal reached cowork. Two saved entries that
    differ only in it are sent as one form, which cowork removes both by."""
    from anton.cloud_turn.session import drain_pending_forget

    memory = {
        "global": {
            "profile": "- Preferred chart color: teal (#008080).",
            "rules": "## Always\n- Use teal for bars.\n- Use teal for bars",
        },
        "project": {},
    }
    session = _real_cloud_session(tmp_path, monkeypatch, memory=memory)

    result = await handle_forget(session, {"entries": [
        {"text": "- Preferred chart color: teal (#008080)", "scope": "global"},
        {"text": "Use teal for bars", "scope": "any"},
    ]})

    assert result.ok is True
    assert '- "Preferred chart color: teal (#008080)." (global profile fact)' in result.content
    assert '- "Use teal for bars." (global rule)' in result.content
    assert '- "Use teal for bars" (global rule)' in result.content
    assert drain_pending_forget(session) == [
        {"text": "preferred chart color: teal (#008080)", "scope": "global"},
        {"text": "use teal for bars", "scope": "global"},
    ]


# ── cloud: a turn whose writes cowork keeps none of (memory_writable false) ──

async def _run_memory_tools_turn(tmp_path, monkeypatch, **fields):
    """One cloud turn off a wire request that carries _MEMORY and ``fields``,
    run through the entrypoint on the real session builder. The turn calls
    forget on a saved rule and memorize on a new one, as the model would.
    Returns the two tool replies and the events the pod wrote."""
    import anton.core.llm.client as llm_client_mod
    from anton.cloud_turn.__main__ import stream_turn
    from anton.cloud_turn.session import _WORKSPACE_PATH_ENV, build_cloud_chat_session
    from anton.core.llm.provider import StreamTextDelta

    monkeypatch.setenv(_WORKSPACE_PATH_ENV, str(tmp_path))
    monkeypatch.setattr(
        llm_client_mod.LLMClient, "from_settings", classmethod(lambda cls, settings: _mock_llm()),
    )
    replies: dict = {}

    def build(request, **kwargs):
        session = build_cloud_chat_session(request, **kwargs)
        # The entrypoint closes the session when the turn ends.
        session._scratchpads = MagicMock(available_packages=[], close_all=AsyncMock())

        async def turn_stream(user_input, **_):
            replies["forget"] = await handle_forget(session, {"entries": [
                {"text": "- Reply in Spanish", "scope": "global"},
            ]})
            replies["memorize"] = await handle_memorize(session, {"entries": [
                {"text": "Answer in French", "kind": "always", "scope": "global"},
                {"text": TEAL, "kind": "profile", "scope": "project"},
            ]})
            yield StreamTextDelta(text="ok")

        session.turn_stream = turn_stream
        return session

    line = json.dumps({
        "protocol_version": 1, "conversation_id": "conv_1", "input": "hi", "memory": _MEMORY, **fields,
    })
    events: list[dict] = []
    await stream_turn(line, events.append, session_builder=build)
    return replies, events


async def test_a_read_only_cloud_turn_changes_nothing_and_sends_no_memory_line(
    tmp_path, monkeypatch, memory_dir,
):
    """cowork drops every save and removal of a turn whose memory is off or
    that is a comparison side, and sends memory_writable false for it. The
    tools then answer as an in-process turn in memory mode "off" does, and the
    pod sends no line for cowork to drop."""
    replies, events = await _run_memory_tools_turn(tmp_path, monkeypatch, memory_writable=False)

    assert replies["forget"] == (
        "Saved memory is read-only in this conversation, so nothing was removed. "
        "The user can remove saved entries where the host's memory settings allow it."
    )
    # Tier 3, a configured state, as in-process with memory off. A cloud turn
    # is never the CLI, so the reply names no /setup.
    assert replies["memorize"] == "Saved memory is read-only in this conversation, so nothing was saved."
    assert [e["kind"] for e in events] == ["delta", "turn_completed"]


@pytest.mark.parametrize("fields", [{}, {"memory_writable": True}])
async def test_a_writable_cloud_turn_still_sends_its_changes(tmp_path, monkeypatch, memory_dir, fields):
    """The same turn off a request without the field, or with true, asks
    cowork for the removal and the save as it did before the field."""
    replies, events = await _run_memory_tools_turn(tmp_path, monkeypatch, **fields)

    assert replies["forget"].ok is True and replies["memorize"].ok is True
    assert {"kind": "memory_forget", "entries": [{"text": "reply in spanish", "scope": "global"}]} in events
    saved = [entry["text"] for event in events if event["kind"] == "memory" for entry in event["entries"]]
    assert saved == ["Answer in French"]


async def test_a_read_only_cloud_turn_recalls_memory_as_a_writable_one(tmp_path, monkeypatch, memory_dir):
    """Read-only stops the writes only. The prompt recalls the request's memory
    exactly as on a writable turn, as an in-process turn in memory mode "off"
    reads the person's memory."""
    import anton.core.session as session_module

    built = {}
    for writable in (True, False):
        # Each session builds its own memory section rather than reading the
        # other's pin, which is shared by conversation id.
        session_module._MEMORY_PINS.clear()
        session = _real_cloud_session(tmp_path, monkeypatch, memory=_MEMORY, memory_writable=writable)
        assert session._cortex.mode == ("autopilot" if writable else "off")
        built[writable] = (await session._build_system_prompt("hola"), session.recalled_preferences())

    prompt, preferences = built[False]
    for line in ("Name: Zoran", "Reply in Spanish", "The staging DB is read-only"):
        assert line in prompt
    assert "Reply in Spanish" in preferences
    assert built[False] == built[True]


def test_requests_require_explicit_scope_even_for_any():
    assert ForgetRequest(text="x", scope="any").scope == "any"
    for bad in ({"text": "x"}, {"text": "", "scope": "global"}, {"text": "- ", "scope": "any"},
                {"text": "x", "scope": "everywhere"}, {"scope": "any"}):
        with pytest.raises(ValueError):
            ForgetRequest.model_validate(bad)


# ── memorize never saves an entry under a guessed kind ───────────────────────

async def test_memorize_rejects_an_unknown_kind_instead_of_saving_a_lesson(tmp_path, memory_dirs):
    global_dir, project_dir = memory_dirs
    _save(memory_dirs)
    before = _files(memory_dirs)
    session = _session(tmp_path, memory_dirs)

    result = await handle_memorize(session, {"entries": [
        {"text": TEAL, "kind": "forget", "scope": "global"},
        {"text": "Prefer bar charts", "scope": "project"},          # no kind at all
    ]})
    await session.settle_memory_writes()

    assert result.ok is False
    assert result.reason == "invalid_type"
    assert f"Not saved: {TEAL!r} (kind 'forget'); 'Prefer bar charts' (kind None)." in result.content
    assert "The kind must be one of always, never, when, lesson, profile." in result.content
    assert "call forget" in result.content
    assert _files(memory_dirs) == before


async def test_memorize_saves_the_valid_entries_and_names_the_rest(tmp_path, memory_dirs):
    global_dir, _ = memory_dirs
    session = _session(tmp_path, memory_dirs)

    result = await handle_memorize(session, {"entries": [
        {"text": "Answer in Spanish", "kind": "always", "scope": "global"},
        {"text": "Prefer bar charts", "kind": "preference", "scope": "global"},
    ]})
    await session.settle_memory_writes()

    assert result.ok is True
    assert result.content.startswith("Memory updated: Encoded always: Answer in Spanish\n")
    assert "Not saved: 'Prefer bar charts' (kind 'preference')." in result.content
    assert "Answer in Spanish" in (global_dir / "rules.md").read_text()
    assert not (global_dir / "lessons.md").exists()


@pytest.mark.parametrize("scope", ["global", "project"])
async def test_later_chat_rule_reaches_the_next_projects_chart_only_when_global(tmp_path, memory_dirs, scope):
    """Drive the tool arguments described to the model, then inspect both real writer prompts."""
    from anton.core.tools.generate_artifact.prompts import build_frontend_system_prompt, build_subagent_system_prompt
    from anton.core.tools.tool_handlers import _recalled_preferences

    first = _session(tmp_path, memory_dirs)
    request = "Please remember this for my later chats: my preferred chart color is teal (#008080)."
    if scope == "project":
        request += " Only in this project."
    prompt = await first._build_system_prompt(request)
    assert "for my later chats" in prompt and "unless the user limits it to this project" in prompt
    rejected = await handle_memorize(first, {"entries": [{"text": TEAL, "kind": "profile", "scope": "project"}]})
    assert not rejected.ok
    assert f"retry with kind='always' and scope='{scope}'" in rejected.content
    saved = await handle_memorize(first, {"entries": [{"text": TEAL, "kind": "always", "scope": scope}]})
    assert saved.ok
    await first.settle_memory_writes()

    other = _session(tmp_path, (memory_dirs[0], tmp_path / "other"), session_id=OTHER_CONV)
    await other._build_system_prompt("Create an HTML bar chart for A 3, B 5, C 2.")
    for writer in (build_subagent_system_prompt, build_frontend_system_prompt):
        system = writer(tmp_path, recalled_preferences=_recalled_preferences(other), stated_preferences="")
        assert (TEAL in system) == (scope == "global")


@pytest.mark.parametrize("denied", ["off", "unavailable"])
async def test_unbranded_memory_access_controls_pin_reuse_independently_of_writes(tmp_path, memory_dirs, denied):
    _save(memory_dirs)
    first = _session(tmp_path, memory_dirs, learned_memory_scope="personal")
    assert TEAL in await first._build_system_prompt("Chart")
    disabled = _session(tmp_path, memory_dirs, mode="off", learned_memory_scope=denied)
    assert TEAL not in await disabled._build_system_prompt("Chart")
    assert TEAL not in disabled.recalled_preferences()
    assert "Name: Ada" not in disabled.recalled_preferences()
    comparison = _session(tmp_path, memory_dirs, mode="off", learned_memory_scope="personal")
    assert TEAL in await comparison._build_system_prompt("Chart")
    assert TEAL in comparison.recalled_preferences()
    assert "read-only" in await handle_forget(comparison, {"entries": [{"text": TEAL, "scope": "global"}]})
    assert TEAL in (memory_dirs[0] / "rules.md").read_text()


@pytest.mark.parametrize("reuse", [True, False])
async def test_forgetting_elsewhere_invalidates_a_warm_chart_prompt(tmp_path, memory_dirs, reuse):
    _save(memory_dirs)
    first = _session(tmp_path, memory_dirs)
    assert TEAL in await first._build_system_prompt("Chart")
    second = _session(tmp_path, memory_dirs, session_id=OTHER_CONV)
    assert TEAL in await second._build_system_prompt("Forget teal")
    result = await handle_forget(second, {"entries": [{"text": TEAL, "scope": "global"}]})
    assert result.ok
    later = first if reuse else _session(tmp_path, memory_dirs)
    assert TEAL not in await later._build_system_prompt("Chart again")
    assert TEAL not in later.recalled_preferences()
    assert "Answer in English" in later.recalled_preferences()
    assert "Never show salaries" in later.recalled_preferences()


async def test_invalid_forget_scope_leaves_duplicates_and_accepts_a_valid_sibling(tmp_path, memory_dirs):
    _save(memory_dirs)
    (memory_dirs[1] / "rules.md").write_text(f"## Always\n- {TEAL}\n")
    session = _session(tmp_path, memory_dirs)
    result = await handle_forget(session, {"entries": [
        {"text": TEAL}, {"text": TEAL, "scope": None}, {"text": TEAL, "scope": "team"},
        {"text": "Answer in English", "scope": "global"},
    ]})
    assert result.ok and "Skipped 3" in result.content
    assert "Answer in English" not in (memory_dirs[0] / "rules.md").read_text()
    assert all(TEAL in (d / "rules.md").read_text() for d in memory_dirs)
    assert (await handle_forget(session, {"entries": [{"text": TEAL, "scope": "any"}]})).ok
    assert all(TEAL not in (d / "rules.md").read_text() for d in memory_dirs)


@pytest.mark.parametrize("scope", ["any", "team", None, 1, [], {}])
async def test_invalid_save_scope_never_falls_back_to_project(tmp_path, memory_dirs, scope):
    session = _session(tmp_path, memory_dirs)
    result = await handle_memorize(session, {"entries": [
        {"text": TEAL, "kind": "always", "scope": scope},
        {"text": "Valid sibling", "kind": "lesson", "scope": "global"},
    ]})
    assert result.ok and "Not saved" in result.content
    await session.settle_memory_writes()
    assert not any(TEAL in text for text in _files(memory_dirs).values())
    assert "Valid sibling" in (memory_dirs[0] / "lessons.md").read_text()


@pytest.mark.parametrize("slot", ["rules", "lessons"])
@pytest.mark.parametrize("error", ["denied", "unicode", "oversize", "fifo"])
async def test_unreadable_store_aborts_discovery_before_mutation(tmp_path, memory_dirs, monkeypatch, slot, error):
    _save(memory_dirs)
    session = _session(tmp_path, memory_dirs)
    path = memory_dirs[1] / f"{slot}.md"
    if error == "fifo":
        if not hasattr(os, "mkfifo"):
            pytest.skip("No FIFOs")
        path.unlink(missing_ok=True)
        os.mkfifo(path)
    elif error == "unicode":
        path.write_bytes(b"\xff")
    elif error == "oversize":
        monkeypatch.setattr(hippocampus, "_MAX_SLOT_BYTES", 1024)
        path.write_bytes(b"x" * 1025)
    else:
        original = hippocampus._read_slot

        def denied(p):
            if p == path:
                raise PermissionError
            return original(p)

        monkeypatch.setattr(hippocampus, "_read_slot", denied)

    result = await handle_forget(session, {"entries": [{"text": TEAL, "scope": "any"}]})
    assert not result.ok and result.reason == "store_unavailable"
    assert "Not found" not in result.content
    assert TEAL in (memory_dirs[0] / "rules.md").read_text()


@pytest.mark.parametrize(("slot", "text"), [("rules", TEAL), ("lessons", "Orders are partitioned by month")])
@pytest.mark.parametrize("failure", [2, 3])
async def test_locked_mutation_read_failure_keeps_every_entry(tmp_path, memory_dirs, monkeypatch, slot, text, failure):
    _save(memory_dirs)
    session = _session(tmp_path, memory_dirs)
    path = memory_dirs[0] / f"{slot}.md"
    before = path.read_bytes()
    original = hippocampus._read_slot
    reads = 0

    def interrupted(p):
        nonlocal reads
        if p == path:
            reads += 1
            if reads == failure:
                raise PermissionError
        return original(p)

    monkeypatch.setattr(hippocampus, "_read_slot", interrupted)
    result = await handle_forget(session, {"entries": [{"text": text, "scope": "global"}]})
    assert not result.ok and result.reason == "store_unavailable"
    assert path.read_bytes() == before


async def test_read_only_comparison_never_migrates_a_legacy_project_profile(tmp_path, memory_dirs):
    _save(memory_dirs)
    (memory_dirs[1] / "profile.md").write_text("# Profile\n- Legacy project fact\n")
    before = _files(memory_dirs)
    session = _session(tmp_path, memory_dirs, mode="off", learned_memory_scope="personal")
    assert TEAL in await session._build_system_prompt("Chart")
    with pytest.raises(PermissionError):
        session._cortex.forget([ForgetRequest(text=TEAL, scope="global")])
    assert _files(memory_dirs) == before


def test_adding_an_identity_never_overwrites_an_unreadable_profile(memory_dirs):
    path = memory_dirs[0] / "profile.md"
    path.write_bytes(b"# Profile\n- saved\n\xff")
    with pytest.raises(UnicodeError):
        Hippocampus(memory_dirs[0]).rewrite_identity(["Name: Ada"])
    assert path.read_bytes() == b"# Profile\n- saved\n\xff"
