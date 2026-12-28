"""Both system prompts tell the agent that the user does not see cell output."""
import pytest

from anton.core.llm.prompt_builder import ChatSystemPromptBuilder, SystemPromptContext


@pytest.mark.parametrize("lean", [False, True])
def test_prompt_says_cell_output_is_not_visible_to_the_user(lean):
    prompt = ChatSystemPromptBuilder().build(
        conversation_started="Tuesday",
        system_prompt_context=SystemPromptContext(),
        proactive_dashboards=False,
        output_dir="/tmp/out",
        lean=lean,
    )
    text = " ".join(prompt.split())

    assert text.count("The user does not see what a cell prints.") == 1
    assert "put it in your reply" in text
    assert "Never refer to printed output as if they can see it" in text
    # The "no tool dumps" rule must keep the exception the visibility rule relies on.
    assert "the user neither asked for nor needs" in text
