"""Host-supplied branding changes self-hosted prompts without changing defaults."""

import hashlib
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from anton.core.llm.identity import (
    _SURFACE_LINES,
    DEPLOYMENT_PRODUCT_SKILL_PREFACE,
    DeploymentIdentity,
    product_lines,
)
from anton.core.llm.prompt_builder import ChatSystemPromptBuilder, SystemPromptContext
from anton.core.llm.provider import LLMResponse, ToolCall
from anton.core.memory.cortex import Cortex
from anton.core.memory.hippocampus import Hippocampus
from anton.core.memory import skills as skills_module
from anton.core.memory.skills import SkillStore
from anton.core.session import ChatSession, ChatSessionConfig
from anton.core.tools.recall_skill import handle_recall_skill
from tests.conftest import make_mock_llm, run_turn


def deployment(name="Acme Cowork"):
    return DeploymentIdentity(kind="self-hosted", product_name=name)


@pytest.mark.parametrize("name", ["Cowork", "Acme Cowork", "Café 🚀", "Acme\u00a0Cowork", "Acme\u2007Cowork", "Ada's $HOME `whoami` $(id)", 'A "quoted" \\ name', "A" * 64])
def test_names_round_trip_without_rewriting(name):
    identity = deployment(name)
    assert identity.product_name == name
    assert DeploymentIdentity.model_validate_json(identity.model_dump_json()) == identity


@pytest.mark.parametrize("name", ["", "A" * 65, " Acme", "Acme ", "\tAcme", "A\nB", "A\rB", "A\x00B", "A\x7fB", "A\u200bB", "A\u202eB", "A\u2028B", 123, None])
def test_invalid_names_are_rejected_without_truncation(name):
    with pytest.raises(ValidationError):
        deployment(name)


def test_deployment_kind_and_fields_are_closed():
    with pytest.raises(ValidationError):
        DeploymentIdentity(kind="web", product_name="Acme")
    with pytest.raises(ValidationError):
        DeploymentIdentity(kind="self-hosted", product_name="Acme", maker="Other")
    with pytest.raises(ValidationError):
        deployment().product_name = "Changed"


_DEFAULT_LINES = [
    "- You are Cowork, an AI agent made by MindsHub. Never identify as, or as "
    "built by, any other AI product or company — you are not ChatGPT, Claude, "
    "Gemini or Copilot, and MindsHub is not OpenAI, Anthropic or Google.",
    "- Cowork runs as a desktop app on macOS, Windows and Linux, and in the browser. "
    "Some features exist on only one of those, so never assume a feature you know "
    "about is reachable from where this user is.",
    "- Unless one of your tools or a service the user connected generates them, you "
    "cannot make photos, realistic or detailed illustrations, video or audio. When "
    "asked for one, say so in your first sentence and offer what you can do instead. "
    "Do not draw a substitute unasked. Charts and diagrams are drawn with code. "
    "Without an image tool, a request that is itself for a simple drawing, such as "
    "line art or a coloring page, is made with code too: that is real output. Call a "
    "drawing what it is, never a photo, an illustration or a video. When a larger piece "
    "of work, such as slides or a page, asks for pictures, illustrations or photos and "
    "you have no image tool, draw simple graphics for it with code. Every time your reply "
    "names them, summary included, call them simple drawn graphics, never illustrations, "
    "artwork or images, and add one sentence saying that real illustrations or photos "
    "need image generation, which you do not have here. A request that is itself for a "
    "simple drawing, or work that asks for no pictures, needs no such sentence.",
]
_DEFAULT_RULE = (
    "- If asked what Cowork is, who makes it, how to install, update or remove it, "
    "which platforms or editions exist, where a setting or feature lives, which models "
    "it can use (including local models such as Ollama or LM Studio), what it costs "
    "or how much is free, what it can make, or which files and computers it can reach, "
    "call `recall_skill(\"cowork-product\")` and answer from it. Do not answer "
    "those from general knowledge, and do not guess or web-search for them. If it "
    "does not cover the question, say so plainly and point the user at "
    "https://docs.mindshub.ai — never fill the gap with a guess."
)


@pytest.mark.parametrize(("surface", "line"), [
    ("desktop", "- This conversation is running in the Cowork desktop app."),
    ("web", "- This conversation is running in Cowork in the browser. Desktop-only features are not reachable from here."),
    ("cli", "- This conversation is running in the anton command-line interface."),
    (None, None), ("nonsense", None),
])
def test_default_product_lines_are_byte_identical(surface, line):
    expected = _DEFAULT_LINES + ([line] if line else []) + [_DEFAULT_RULE]
    assert product_lines(surface) == expected
    assert product_lines(surface, None) == expected


@pytest.mark.parametrize(("surface", "digest"), [
    (None, "049d9f3473a6ad9cd267f6b80f7ea5cbcabca0cbc37697e5ccfb4b1eaaaae9a8"),
    ("desktop", "0cbb4e9730c6886d00b64538e3c1bbd467ceacb8d04833ce45395eaa4df68ec0"),
    ("web", "48e8e4bf8458cb82e1737ffecca90ad45b24792f1a246ba1d5da657d79de567c"),
    ("cli", "5b486a28091ce2cfb9b7d79b312d0db3e350821963ad42abfde90eeb54270dd0"),
])
def test_complete_default_builder_output_is_byte_identical(surface, digest):
    # Snapshot the current complete default prompt for each surface (no host
    # flags: ENG-4684 inline visuals are off, so these match pre-ENG-4684), including
    # shared geography guidance and session context. Update only after reviewing
    # the full assembled-prompt diff for intentional changes.
    prompt = ChatSystemPromptBuilder().build(
        conversation_started="Sunday, October 18, 2026",
        system_prompt_context=SystemPromptContext(
            prefix="Host prefix", runtime_context="Configured model", suffix="Host suffix",
        ),
        proactive_dashboards=False,
        output_dir="/tmp/output",
        product_lines=product_lines(surface),
        memory_context="\n\nPersonal memory",
        project_context="\n\nProject context",
        self_awareness_context="\n\nProject facts",
        datasource_context="\n\nConnected data",
        workspace_context="\n\nWorkspace discovery",
    )
    assert hashlib.sha256(prompt.encode()).hexdigest() == digest


# The self-hosted line replaces the surface line whatever surface the host
# reports, including a desktop one.
@pytest.mark.parametrize("surface", ["desktop", "web", "cli", None])
@pytest.mark.parametrize("name", ["Acme Cowork", "Cowork"])
async def test_host_identity_and_memory_status_reach_the_model(tmp_path, name, surface):
    llm = make_mock_llm()
    cortex = Cortex(Hippocampus(tmp_path / "global"), Hippocampus(tmp_path / "project"))
    session = ChatSession(ChatSessionConfig(
        llm_client=llm, surface=surface, deployment_identity=deployment(name),
        learned_memory_scope="personal", cortex=cortex, background_memory=False,
    ))
    try:
        await run_turn(session, "Who are you and what do you remember about me?")
        prompt = llm.plan.call_args.kwargs["system"]
        assert "You are Anton" not in prompt
        assert prompt.startswith("You are an AI coworker")
        assert f'Deployment product name: "{name}"' in prompt
        assert "made by MindsHub" in prompt
        assert "self-hosted deployment accessed in the browser" in prompt
        for line in _SURFACE_LINES.values():
            assert line.removeprefix("- ") not in prompt
        assert "The operator installs, updates and removes this deployment" in prompt
        assert "No personal memories are saved" in prompt
        assert "not remembered user preferences" in prompt
    finally:
        await session.close()


async def test_scope_without_deployment_identity_does_not_change_prompt(tmp_path):
    cortex = Cortex(Hippocampus(tmp_path / "global"), Hippocampus(tmp_path / "project"))
    prompts = []
    for scope in (None, "personal"):
        session = ChatSession(ChatSessionConfig(
            llm_client=make_mock_llm(), surface="desktop", cortex=cortex,
            learned_memory_scope=scope, started_at=datetime(2026, 10, 18),
        ))
        try:
            prompts.append(await session._build_system_prompt("hello"))
        finally:
            await session.close()
    assert prompts[0] == prompts[1]
    assert "Learned memory status" not in prompts[0]


@pytest.mark.parametrize("scope", [None, "personal", "shared", "unavailable", "off"])
async def test_missing_cortex_never_claims_empty_personal_memory(scope):
    session = ChatSession(ChatSessionConfig(
        llm_client=make_mock_llm(), deployment_identity=deployment(), learned_memory_scope=scope,
    ))
    try:
        prompt = await session._build_system_prompt("what do you remember?")
        assert "No personal memories are saved" not in prompt
        assert ("Learned memory is off" if scope == "off" else "memory is unavailable") in prompt
    finally:
        await session.close()


def builtin_skill_store(tmp_path):
    return SkillStore(
        root=tmp_path / "skills",
        builtin_root=Path(skills_module.__file__).parent / "builtin_skills",
    )


@pytest.mark.parametrize("surface", ["desktop", "web", "cli", None])
async def test_default_session_recalls_the_unchanged_product_skill(tmp_path, surface):
    store = builtin_skill_store(tmp_path)
    session = ChatSession(ChatSessionConfig(llm_client=make_mock_llm(), surface=surface))
    session._skill_store = store
    try:
        result = await handle_recall_skill(session, {"label": "cowork-product"})
    finally:
        await session.close()
    assert result.ok
    text = result.content
    assert "Use these facts verbatim." in text
    assert "TRUSTED DEPLOYMENT FACTS COME FIRST" not in text
    # Nothing sits between the procedure heading and the skill file's own text.
    body = store.load("cowork-product").declarative_md.strip()
    assert text.endswith("## Procedure (Stage 1 — declarative)\n\n" + body)


async def test_recalled_product_skill_defers_to_trusted_deployment(tmp_path):
    store = builtin_skill_store(tmp_path)
    session = SimpleNamespace(_skill_store=store, history=[], _deployment_identity=deployment())
    result = await handle_recall_skill(session, {"label": "cowork-product"})
    assert result.ok
    text = result.content
    assert text.index(DEPLOYMENT_PRODUCT_SKILL_PREFACE) < text.index("COWORK — PRODUCT FACTS")
    assert "take precedence" in text
    assert "Keep using that name after recalling this skill. MindsHub remains the maker." in text
    assert "The hosted browser's provider restrictions" in text
    assert "below do not describe self-hosted deployments" in text
    assert "When no self-hosted deployment is declared" not in text
    # The default facts follow the preface unchanged.
    assert text.endswith(store.load("cowork-product").declarative_md.strip())
    assert "Use these facts verbatim." in text
    assert "https://mindshub.ai/download" in text
    assert "Desktop updates itself" in text
    assert "- In the browser, at https://cowork.mindshub.ai" in text


async def test_deployment_preface_leads_only_the_product_skill(tmp_path):
    session = SimpleNamespace(
        _skill_store=builtin_skill_store(tmp_path), history=[], _deployment_identity=deployment(),
    )
    result = await handle_recall_skill(session, {"label": "build-html-dashboard"})
    assert result.ok
    assert "TRUSTED DEPLOYMENT FACTS COME FIRST" not in result.content


async def test_identity_remains_authoritative_in_model_call_after_recall(tmp_path):
    llm = make_mock_llm()
    llm.plan.side_effect = [
        LLMResponse(
            content="", stop_reason="tool_use",
            tool_calls=[ToolCall(id="product", name="recall_skill", input={"label": "cowork-product"})],
        ),
        LLMResponse(content="Ask your operator about updates.", stop_reason="end_turn"),
    ]
    session = ChatSession(ChatSessionConfig(llm_client=llm, deployment_identity=deployment()))
    session._skill_store = builtin_skill_store(tmp_path)
    try:
        await run_turn(session, "How do I update this deployment?")
        assert llm.plan.call_count == 2
        after_recall = llm.plan.call_args.kwargs
        assert all("You are Anton" not in call.kwargs["system"] for call in llm.plan.call_args_list)
        assert 'Deployment product name: "Acme Cowork"' in after_recall["system"]
        assert "Keep the deployment facts above authoritative after recall" in after_recall["system"]
        results = [
            block["content"]
            for message in after_recall["messages"] if isinstance(message.get("content"), list)
            for block in message["content"] if block.get("type") == "tool_result"
        ]
        assert any(DEPLOYMENT_PRODUCT_SKILL_PREFACE in content for content in results)
    finally:
        await session.close()


# A request for an image or a video is not a question about the product, so the
# skill is never recalled for it: the rule has to ride in the always-on lines,
# on every surface and in a self-hosted deployment too.
@pytest.mark.parametrize("identity", [None, deployment()])
@pytest.mark.parametrize("surface", ["desktop", "web", "cli", None])
def test_every_prompt_says_what_cannot_be_made(surface, identity):
    joined = "\n".join(product_lines(surface, identity))
    assert "cannot make photos, realistic or detailed illustrations, video or audio" in joined
    assert "say so in your first sentence" in joined
    # A bare "cannot make images" made the agent refuse a coloring page it can draw.
    assert "a coloring page" in joined and "that is real output" in joined
    # Asked for a realistic picture, it offers a drawing rather than making one.
    assert "Do not draw a substitute unasked" in joined
    assert "never a photo, an illustration or a video" in joined
    # Asked for "a pitch deck with nice illustrations" without an image tool,
    # the agent drew SVGs and called them illustrations.
    assert "When a larger piece of work, such as slides or a page, asks for pictures" in joined
    # A coloring page or a chart deck is not asked to carry the disclaimer.
    assert "A request that is itself for a simple drawing, or work that asks for no pictures, needs no such sentence" in joined
    assert "summary included, call them simple drawn graphics, never illustrations" in joined
    assert "real illustrations or photos need image generation" in joined


# Where generate_image is offered, its prompt sends illustrations, icons and
# logos to it and forbids drawing them with code. The always-on line rides in
# that same prompt, so its draw-with-code sentence must stay conditional on
# there being no image tool and must not name an icon or a logo.
def test_draw_with_code_sentence_does_not_contradict_the_image_tool():
    from anton.core.llm.identity import _CANNOT_MAKE_LINE
    from anton.core.tools.tool_defs import _IMAGES_PROMPT_HEAD

    drawn = _CANNOT_MAKE_LINE.split("Charts and diagrams are drawn with code.")[1]
    drawn = drawn.split("Call a drawing what it is")[0]
    assert drawn.startswith(" Without an image tool,")
    for word in ("icon", "logo", "illustration"):
        assert word not in drawn
    # The image prompt still draws charts and diagrams with code, as this line does.
    assert "Charts, plots and diagrams of data are still drawn with code" in _IMAGES_PROMPT_HEAD
