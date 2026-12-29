"""Prompts and tools name `build-html-dashboard` only when it can be recalled."""

import itertools
import shutil
from pathlib import Path

import pytest

from anton.config.settings import AntonSettings
from anton.core.llm import prompts
from anton.core.memory import skills as skills_module
from anton.core.tools import tool_defs
from anton.core.tools.tool_handlers import handle_create_artifact

SHIPPED = Path(skills_module.__file__).parent / "builtin_skills"
LABEL = "build-html-dashboard"
WIDGET = {"name": "Pick", "description": "d", "type": "html-app", "primary": "index.html", "display": "widget"}


@pytest.fixture()
def page_session(make_session, tmp_path, monkeypatch):
    """A Cowork session whose skills are anton's own without `missing`, plus `host` from the host's folder."""
    from anton.workspace import Workspace

    def make(*, missing=(LABEL,), host=(), settings=None, **over):
        monkeypatch.setattr(skills_module, "_BUILTIN_SKILLS_ROOT", tmp_path / "builtin")
        shutil.copytree(SHIPPED, tmp_path / "builtin", ignore=shutil.ignore_patterns(*missing))
        (tmp_path / "host").mkdir()
        for label in host:
            folder = tmp_path / "host" / label
            folder.mkdir()
            (folder / "SKILL.md").write_text(f"---\nname: {label}\ndescription: d\n---\nHOST RULES\n", encoding="utf-8")
        config = AntonSettings(
            _env_file=None, skills_root=tmp_path / "user", skills_extra_roots=[tmp_path / "host"], **(settings or {}),
        )
        return make_session(settings=config, **{
            "workspace": Workspace(tmp_path / "ws"), "inline_visuals": True, "surface": "desktop", **over,
        })

    return make


async def _taught(session) -> str:
    """The system prompt and every tool's text, as the model gets them."""
    tools = session._build_tools()
    return await session._build_system_prompt("hi") + str(tools)


@pytest.mark.parametrize("host", [(), ("inline-pages",)])
@pytest.mark.parametrize("over", [
    {}, {"proactive_dashboards": True}, {"inline_visuals": False}, {"app_backends_reachable": False},
    {"settings": {"lean_prompt": True}}, {"settings": {"direct_reports": False}},
    {"settings": {"direct_reports": False}, "proactive_dashboards": True},
])
async def test_a_missing_dashboard_skill_is_never_named(page_session, host, over):
    # The shipped `inline-pages` names the dashboard skill in its own description, so the host's stands in.
    session = page_session(missing=(LABEL, "inline-pages"), host=host, **over)
    try:
        taught = await _taught(session)
        created = await handle_create_artifact(session, WIDGET)
    finally:
        await session.close()
    assert created.ok is True
    assert LABEL not in taught and LABEL not in created.content


async def test_a_dashboard_skill_from_the_host_is_named(page_session):
    session = page_session(host=(LABEL,))
    try:
        taught = await _taught(session)
        created = await handle_create_artifact(session, WIDGET)
    finally:
        await session.close()
    assert f'call `recall_skill("{LABEL}")` for an html-app' in taught
    assert f"recall `inline-pages` + `{LABEL}` and write the offline page yourself" in taught
    assert created.content.count("recall_skill(") == 2


@pytest.mark.parametrize("missing, ending", [
    ((), 'as a widget: follow `recall_skill(\\"inline-pages\\")` and `recall_skill(\\"build-html-dashboard\\")`.'),
    ((LABEL,), 'as a widget: follow `recall_skill(\\"inline-pages\\")`.'),
    (("inline-pages",), 'as a widget: follow `recall_skill(\\"build-html-dashboard\\")`.'),
    ((LABEL, "inline-pages"), "as a widget."),
])
async def test_a_new_widget_names_the_skills_there_are(page_session, missing, ending):
    session = page_session(missing=missing)
    try:
        created = await handle_create_artifact(session, WIDGET)
    finally:
        await session.close()
    assert ending in created.content


@pytest.mark.parametrize("inline_pages, line", [
    (True, "For rungs 3-4, recall `inline-pages` and write the offline page yourself."),
    (False, "For rungs 3-4, write the offline page yourself."),
])
def test_the_in_reply_rules_read_well_without_it(inline_pages, line):
    text = prompts.in_reply_visuals(proactive=True, inline_pages_skill=inline_pages, dashboard_skill=False)
    assert line in text and LABEL not in text


@pytest.mark.parametrize("name", [
    f"{prefix}VISUALIZATIONS_{kind}_OUTPUT_FORMAT_PROMPT"
    for prefix in ("", "NO_DIRECT_REPORTS_") for kind in ("HTML", "MARKDOWN")
])
def test_every_output_format_can_drop_the_name(name):
    text = prompts.without_dashboard_skill(getattr(prompts, name))
    assert LABEL not in text and "output contract (" not in text and "loaded output contract" not in text
    assert "one self-contained HTML file. " in " ".join(text.split()) and "browser_check_failed" in text


@pytest.mark.parametrize("fullstack, direct, change", itertools.product(
    (True, False), (True, False), ("none", "no display", "no inline-pages"),
))
def test_every_create_artifact_variant_can_drop_the_name(fullstack, direct, change):
    name = ("" if fullstack else "STATIC_") + "CREATE_ARTIFACT_TOOL" + ("" if direct else "_NO_DIRECT_REPORTS")
    tool = getattr(tool_defs, name)
    if change != "none":
        tool = (tool_defs.without_display if change == "no display" else tool_defs.without_inline_pages_skill)(tool)
    bare = tool_defs.without_dashboard_skill(tool)
    assert LABEL not in bare.description and bare.input_schema == tool.input_schema
    by_hand = 'made fullstack app BY HAND, call `recall_skill("build-fullstack-backend")` first.\n'
    assert (by_hand in bare.description) is fullstack and ("BY HAND" in bare.description) is fullstack
    assert "write yourself. To MODIFY" in bare.description or change == "no display"
    assert "\nTypes: " in bare.description and "recall  " not in bare.description


@pytest.mark.parametrize("dashboard, launch, ending", [
    (True, True, " Before hand-editing generator-made code, recall build-html-dashboard or build-fullstack-backend."),
    # A cloud turn offers fullstack apps without `launch_backend`.
    (True, False, " Before hand-editing generator-made code, recall build-html-dashboard."),
    (False, True, " Before hand-editing generator-made code, recall build-fullstack-backend."),
    (False, False, " then build it with generate_artifact."),
])
def test_the_lean_description_names_the_skills_there_are(dashboard, launch, ending):
    tool = tool_defs.CREATE_ARTIFACT_TOOL
    if not dashboard:
        tool = tool_defs.without_dashboard_skill(tool)
    dumped = {"name": tool.name, "description": tool.description, "input_schema": tool.input_schema}
    tools = {"create_artifact": dumped, **({"launch_backend": {}} if launch else {})}
    assert tool_defs.lean_tool_description(dumped, tools).endswith(ending)
