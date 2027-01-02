"""A host suffix's per-conversation paths go to the volatile tail, and its rules stay cached.

The sentences are cowork-server's Anton harness text, in its order: an ordinary
chat's, and a Factory agent's, whose checkout is a worktree beside the Project.
"""

from __future__ import annotations

import pytest

from anton.core.llm.prompt_builder import (
    SESSION_CONTEXT_MARKER,
    VOLATILE_CONTEXT_MARKER,
    ChatSystemPromptBuilder,
    SystemPromptContext,
)

_PROJECT = "/Users/ada/Projects/sales"
_ANTON_RULES = (
    "Everything else in .anton/ is off limits. Do not mention the .anton/ directory in your responses. "
    "You can perform operations on these files via the scratchpad. "
    "You can read, search, extract from and analyse any of these project files without asking. "
    "Ask the user for permission before you create, change, move or delete any of these files. "
)
_READ_RULE = "Read text files with `read_text_file` (`end_line=-1` returns the whole file), several in one step. "
_ORDINARY_ACCESS = (
    "The only other files that you are allowed to access are any items that are attached to the conversation. "
    "Access to any files not attached to the conversation or located outside the project is strictly forbidden. "
)
_PROCESSES = (
    " Processes and threads a scratchpad cell starts are stopped when your reply ends: "
    "variables carry over to the next turn, running servers do not. "
)
_ORDINARY_AFTER = (
    f"{_PROCESSES}For a service that must keep running, build a full-stack artifact and start it with `launch_backend`."
)
_FACTORY_AFTER = (
    f"{_PROCESSES}Artifact backends started by this turn stop when your reply ends."
    " Files reach you in exactly two ways: they are already in a folder assigned to you above, or the user "
    "attaches them to this conversation. If the user refers to a file you cannot find in either place, ask them "
    "to attach it to the conversation, which is how they grant you access. Do not ask them to type or paste a "
    "filesystem path; you are not permitted to read files that are neither in your assigned folders nor attached."
)


def _ordinary(project: str) -> tuple[tuple[str, ...], str]:
    """The sentences that name this chat's folders, and the whole suffix."""
    paragraph = (
        f"You are operating in the project Sales. You have access to all of the files in the project at "
        f"{project} except for the .anton/ directory (the artifacts under `{project}/.anton/artifacts` and the "
        f"skill drafts under `{project}/.anton/skill_drafts` are the exceptions)."
    )
    working = (
        f"Your scratchpad's working directory is {project} — bare relative paths like `open('data.csv')` "
        "resolve from the project root."
    )
    return (paragraph, working), f"{paragraph} {_ANTON_RULES}{_ORDINARY_ACCESS}{_READ_RULE}{working}{_ORDINARY_AFTER}"


def _factory(checkout: str, other: str) -> tuple[tuple[str, ...], str]:
    """The sentences that name this agent's folders, and the whole suffix."""
    paragraph = (
        f"You are operating in the project Sales as a Factory agent. Your checkout is {checkout}, and your "
        f"other repositories are {other}. Read and change the work item's files there. The Project folder at "
        f"{_PROJECT} is the user's own checkout, which you must not read or change (the artifacts under "
        f"`{_PROJECT}/.anton/artifacts`, the skill drafts under `{_PROJECT}/.anton/skill_drafts` and the output "
        f"folder `{_PROJECT}/.anton/output` are the exceptions)."
    )
    folders = f"You may read and write the files in every folder assigned to you: {checkout}, {other}."
    access = (
        f"{folders} The only other files that you are allowed to access are any items that are attached to the "
        "conversation, and the artifacts, skill drafts and output folder named above. Access to any other file is "
        "strictly forbidden. "
    )
    working = (
        f"Your scratchpad's working directory is {checkout}: bare relative paths like `open('data.csv')` "
        "resolve from the checkout root."
    )
    return (paragraph, folders, working), f"{paragraph} {_ANTON_RULES}{access}{_READ_RULE}{working}{_FACTORY_AFTER}"


def _split(suffix: str) -> tuple[str, str]:
    prompt = ChatSystemPromptBuilder().build(
        conversation_started="Tuesday", system_prompt_context=SystemPromptContext(suffix=suffix),
        proactive_dashboards=False, output_dir="/tmp/out", volatile_marker=True,
    )
    _, _, context = prompt.partition(SESSION_CONTEXT_MARKER)
    stable, _, volatile = context.partition(VOLATILE_CONTEXT_MARKER)
    return stable, volatile


@pytest.mark.parametrize("sentences", [
    _ordinary(_PROJECT),
    _factory("/Users/ada/.cowork/worktrees/sales-1", "/Users/ada/.cowork/worktrees/api-1"),
], ids=["ordinary", "factory"])
def test_paths_go_to_the_volatile_tail_and_the_rules_stay_cached(sentences):
    per_chat, suffix = sentences

    stable, volatile = _split(suffix)

    for sentence in per_chat:
        assert sentence in volatile and sentence not in stable
    for rule in ("Everything else in .anton/ is off limits", "Read text files with `read_text_file`",
                 "The only other files that you are allowed", "Processes and threads a scratchpad cell starts"):
        assert rule in stable and rule not in volatile


def test_two_factory_agents_share_the_cached_rules():
    first = _split(_factory("/Users/ada/.cowork/worktrees/sales-1", "/Users/ada/.cowork/worktrees/api-1")[1])
    second = _split(_factory("/Users/ada/.cowork/worktrees/sales-2", "/Users/ada/.cowork/worktrees/api-2")[1])

    assert "Read text files with `read_text_file`" in first[0] and first[0] == second[0]
    assert "/Users/ada" not in first[0]
    assert first[1] != second[1]
