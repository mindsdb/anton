"""The prompts and the scratchpad description offer print_to_user() only when asked to."""
from __future__ import annotations

import pytest

from anton.core.llm.prompt_builder import ChatSystemPromptBuilder, SystemPromptContext
from anton.core.tools.tool_defs import lean_scratchpad_description, scratchpad_tool


def _prompt(**kwargs) -> str:
    return " ".join(ChatSystemPromptBuilder().build(
        conversation_started="Tuesday", system_prompt_context=SystemPromptContext(),
        proactive_dashboards=False, output_dir="/tmp/out", **kwargs,
    ).split())


@pytest.mark.parametrize("variant", [
    {}, {"lean": True}, {"classify": False}, {"web_search": False}, {"internet_research": False},
])
def test_the_rule_replaces_the_visibility_rule_in_every_prompt(variant):
    offered = _prompt(print_to_user=True, **variant)
    assert offered.count("The user does not see what a cell or `run_command` prints.") == 1
    assert "The user does not see what a cell prints." not in offered
    assert 'call `print_to_user(text, format="text")` in a cell' in offered
    assert "run it in that cell with `subprocess`" in offered
    assert "don't repeat it: what it lists counts as given in full." in offered
    assert "put it in your reply as a code block" not in offered
    assert "print_to_user" not in _prompt(**variant)


@pytest.mark.parametrize("variant", [
    {}, {"classify": False}, {"web_search": False}, {"internet_research": False},
])
def test_the_descriptions_offer_the_helper_only_when_asked(variant):
    helper = "print_to_user(text, format)"
    assert helper in scratchpad_tool(print_to_user=True, **variant).description
    assert helper in lean_scratchpad_description(print_to_user=True, **variant)
    assert "print_to_user" not in scratchpad_tool(**variant).description
    assert "print_to_user" not in lean_scratchpad_description(**variant)
