"""Tests for the procedural-memory section in the chat system prompt."""

from __future__ import annotations

from pathlib import Path

import pytest

from anton.core.llm.prompt_builder import SESSION_CONTEXT_MARKER, ChatSystemPromptBuilder, SystemPromptContext
from anton.core.memory.skills import Skill, SkillStore


@pytest.fixture()
def empty_store(tmp_path: Path) -> SkillStore:
    return SkillStore(root=tmp_path / "skills_empty")


@pytest.fixture()
def populated_store(tmp_path: Path) -> SkillStore:
    s = SkillStore(root=tmp_path / "skills_populated")
    for label, desc in [
        ("csv_summary", "User asks to explore or summarize a CSV file."),
        ("web_scraping", "User asks to scrape data from a website."),
        ("api_fetcher", "User asks to fetch data from a JSON API."),
    ]:
        s.save(
            Skill(
                label=label,
                name=label.replace("_", " ").title(),
                description=desc,
                declarative_md="step 1\nstep 2",
                created_at="2026-04-10T12:00:00+00:00",
                provenance="manual",
            )
        )
    return s


def _build_prompt(builder: ChatSystemPromptBuilder, **overrides) -> str:
    defaults = dict(
        conversation_started="2026-04-10T12:00:00+00:00",
        system_prompt_context=SystemPromptContext(runtime_context="test runtime"),
        proactive_dashboards=False,
        output_dir="",
    )
    defaults.update(overrides)
    return builder.build(**defaults)


class TestProceduralMemorySection:
    def test_no_store_omits_section(self):
        builder = ChatSystemPromptBuilder()
        prompt = _build_prompt(builder, skill_store=None)
        assert "Procedural memory" not in prompt

    def test_empty_store_omits_section(self, empty_store: SkillStore):
        builder = ChatSystemPromptBuilder()
        prompt = _build_prompt(builder, skill_store=empty_store)
        assert "Procedural memory" not in prompt

    def test_populated_store_renders_section(self, populated_store: SkillStore):
        builder = ChatSystemPromptBuilder()
        prompt = _build_prompt(builder, skill_store=populated_store)
        assert "## Procedural memory" in prompt
        # All labels are listed
        assert "`csv-summary`" in prompt
        assert "`web-scraping`" in prompt
        assert "`api-fetcher`" in prompt
        # And their description
        assert "explore or summarize a CSV" in prompt
        assert "scrape data from a website" in prompt
        assert "fetch data from a JSON API" in prompt

    def test_section_mentions_recall_skill_tool(
        self, populated_store: SkillStore
    ):
        builder = ChatSystemPromptBuilder()
        prompt = _build_prompt(builder, skill_store=populated_store)
        # The section instructs the LLM how to use them
        assert "recall_skill" in prompt

    def test_section_is_in_the_shared_part_before_session_context(
        self, populated_store: SkillStore
    ):
        builder = ChatSystemPromptBuilder()
        prompt = _build_prompt(
            builder,
            memory_context="\n\n## Memory context\nMEMORY HERE",
            datasource_context="\n\n## Datasources\nDS HERE",
            skill_store=populated_store,
        )
        # Saved skills are the same in every project, so they sit in the shared,
        # cacheable part; datasources and memory are project-specific.
        memory_pos = prompt.find("MEMORY HERE")
        ds_pos = prompt.find("DS HERE")
        proc_pos = prompt.find("## Procedural memory")
        boundary = prompt.find(SESSION_CONTEXT_MARKER)
        assert -1 not in (memory_pos, ds_pos, proc_pos, boundary)
        assert proc_pos < boundary < ds_pos < memory_pos
        assert prompt.count(SESSION_CONTEXT_MARKER) == 1

    def test_shared_part_is_identical_across_projects(self, populated_store: SkillStore):
        builder = ChatSystemPromptBuilder()

        def build(name):
            return _build_prompt(
                builder,
                project_context=f"\n\n## Project\n{name}",
                datasource_context=f"\n\n## Datasources\n{name} db",
                memory_context=f"\n\n## Memory\n{name} notes",
                skill_store=populated_store,
            )

        alpha, beta = build("alpha"), build("beta")
        assert alpha.split(SESSION_CONTEXT_MARKER)[0] == beta.split(SESSION_CONTEXT_MARKER)[0]
        assert "alpha" not in alpha.split(SESSION_CONTEXT_MARKER)[0]
        assert {"alpha", "alpha db", "alpha notes"} <= set(
            line.strip() for line in alpha.split(SESSION_CONTEXT_MARKER)[1].splitlines())

    def test_no_session_context_means_no_boundary(self):
        prompt = _build_prompt(ChatSystemPromptBuilder())
        assert SESSION_CONTEXT_MARKER not in prompt

    def test_section_is_compact(self, populated_store: SkillStore):
        """Sanity check: ~50 tokens per skill or less.

        We don't want the procedural memory section to dominate the
        prompt — it's a navigational index, not the actual procedures.
        """
        builder = ChatSystemPromptBuilder()
        prompt = _build_prompt(builder, skill_store=populated_store)
        section_start = prompt.find("## Procedural memory")
        section = prompt[section_start:]
        # Three skills, header + intro + bullets — keep it under ~600 chars
        assert len(section) < 1000

    def test_handles_skill_without_description(self, tmp_path: Path):
        s = SkillStore(root=tmp_path / "skills_partial")
        s.save(
            Skill(
                label="bare",
                name="Bare",
                description="",
                declarative_md="x",
                created_at="2026-04-10T12:00:00+00:00",
                provenance="manual",
            )
        )
        builder = ChatSystemPromptBuilder()
        prompt = _build_prompt(builder, skill_store=s)
        assert "`bare`" in prompt
        # No crash, even with no description

    def test_skip_section_when_store_raises(self, tmp_path: Path, monkeypatch):
        """If the store blows up at read time, the section is omitted gracefully."""
        s = SkillStore(root=tmp_path / "skills_broken")

        def boom(self):
            raise RuntimeError("disk on fire")

        monkeypatch.setattr(SkillStore, "list_summaries", boom)
        builder = ChatSystemPromptBuilder()
        prompt = _build_prompt(builder, skill_store=s)
        assert "Procedural memory" not in prompt


def test_system_prompt_has_no_volatile_clock():
    """ENG-1092: the live clock must stay OUT of the cached system prefix; the
    model reads "now" from each message's bracketed timestamp instead."""
    builder = ChatSystemPromptBuilder()
    prompt = _build_prompt(builder)
    assert "Current date and time" not in prompt
    assert "prefixed with the time they were sent" in prompt


def test_the_system_prompt_says_message_stamps_are_utc():
    """A bare stamp read as local time made an evening report in the Americas
    take tomorrow for today; the prompt names the zone once."""
    prompt = _build_prompt(ChatSystemPromptBuilder())
    assert "sent, in UTC, not the user's local time" in prompt


def test_a_tool_prompt_starts_its_own_paragraph():
    from anton.core.tools.tool_defs import ToolDef

    tool = ToolDef(name="t", description="d", input_schema={}, handler=None, prompt="TOOL NOTE: use t.")
    prompt = ChatSystemPromptBuilder().build(
        conversation_started="2026-07-31T12:00:00+00:00",
        system_prompt_context=SystemPromptContext(runtime_context="test"),
        proactive_dashboards=False,
        output_dir="",
        tool_defs=[tool],
    )
    assert "\n\nTOOL NOTE: use t." in prompt
