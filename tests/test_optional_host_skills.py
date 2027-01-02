"""Cowork's own skills come from the host; prompts and tools name them only when they can be recalled."""

import shutil
from pathlib import Path

import pytest

from anton.config.settings import AntonSettings
from anton.core.llm.identity import DeploymentIdentity, product_lines
from anton.core.memory import skills as skills_module
from anton.core.tools import tool_defs
from anton.core.tools.tool_handlers import handle_create_artifact
from tests.conftest import write_host_skill

SHIPPED = Path(skills_module.__file__).parent / "builtin_skills"
HOST_SKILLS = ("cowork-product", "inline-pages", "build-html-dashboard")
SELF_HOSTED = DeploymentIdentity(kind="self-hosted", product_name="Acme Cowork")


@pytest.fixture()
def host_session(make_session, tmp_path, monkeypatch):
    """A Cowork session on anton's own skills; `host_labels` come from the host's folder."""
    from anton.workspace import Workspace

    monkeypatch.setattr(skills_module, "_BUILTIN_SKILLS_ROOT", SHIPPED)

    def make(*host_labels, **over):
        host = tmp_path / "host"
        host.mkdir()
        for label in host_labels:
            write_host_skill(host, label)
        settings = AntonSettings(_env_file=None, skills_root=tmp_path / "user", skills_extra_roots=[host])
        config = {"workspace": Workspace(tmp_path / "ws"), "inline_visuals": True, "surface": "desktop", **over}
        return make_session(settings=settings, **config)

    return make


async def _taught(session) -> str:
    """The system prompt and every tool's text, as the model gets them."""
    tools = session._build_tools()
    return await session._build_system_prompt("hi") + str(tools)


def test_anton_ships_none_of_them():
    assert not [label for label in HOST_SKILLS if (SHIPPED / label).exists()]


@pytest.mark.parametrize("identity", [None, SELF_HOSTED])
async def test_a_missing_product_skill_is_never_named(host_session, identity):
    session = host_session("inline-pages", deployment_identity=identity)
    try:
        taught = await _taught(session)
    finally:
        await session.close()
    assert "cowork-product" not in taught
    assert "never guess a feature" in taught if identity else "never fill the gap with a guess" in taught


@pytest.mark.parametrize("identity", [None, SELF_HOSTED])
async def test_a_product_skill_from_the_host_is_named(host_session, identity):
    session = host_session("cowork-product", deployment_identity=identity)
    try:
        assert 'recall_skill("cowork-product")' in await _taught(session)
    finally:
        await session.close()


@pytest.mark.parametrize("identity", [None, SELF_HOSTED])
def test_product_lines_without_the_skill_change_only_the_last_line(identity):
    named, bare = product_lines("desktop", identity), product_lines("desktop", identity, product_skill=False)
    assert named[:-1] == bare[:-1]
    assert "recall" not in bare[-1]


async def test_the_answer_is_kept_for_the_whole_session(host_session, tmp_path):
    session = host_session("cowork-product", "inline-pages")
    try:
        before = await _taught(session)
        shutil.rmtree(tmp_path / "host")
        after = await _taught(session)
    finally:
        await session.close()
    assert 'recall_skill("cowork-product")' in before and 'recall_skill("cowork-product")' in after


_WIDGET = {"name": "Pick", "description": "d", "type": "html-app", "primary": "index.html", "display": "widget"}


@pytest.mark.parametrize("over", [{}, {"proactive_dashboards": True}, {"app_backends_reachable": False}])
async def test_a_missing_inline_pages_skill_is_never_named(host_session, over):
    session = host_session("cowork-product", "build-html-dashboard", **over)
    try:
        taught = await _taught(session)
        created = await handle_create_artifact(session, _WIDGET)
    finally:
        await session.close()
    assert created.ok is True
    assert "inline-pages" not in taught and "inline-pages" not in created.content
    # Widgets stay on offer, with the host's page skill.
    assert 'display="widget"' in taught and "`build-html-dashboard` and write" in taught
    assert "build-html-dashboard" in created.content


async def test_an_inline_pages_skill_from_the_host_is_named(host_session):
    session = host_session("inline-pages", "build-html-dashboard")
    try:
        taught = await _taught(session)
        created = await handle_create_artifact(session, _WIDGET)
    finally:
        await session.close()
    assert "Uses `anton` API (`inline-pages` skill)." in taught
    assert taught.count("`inline-pages` + `build-html-dashboard` and write") == 2
    assert "inline-pages" in created.content


@pytest.mark.parametrize("tool", [
    tool_defs.CREATE_ARTIFACT_TOOL,
    tool_defs.STATIC_CREATE_ARTIFACT_TOOL,
    tool_defs.CREATE_ARTIFACT_TOOL_NO_DIRECT_REPORTS,
    tool_defs.STATIC_CREATE_ARTIFACT_TOOL_NO_DIRECT_REPORTS,
])
def test_every_create_artifact_variant_can_drop_the_name(tool):
    bare = tool_defs.without_inline_pages_skill(tool)
    assert bare.description == tool.description.replace("`inline-pages` + ", "")
    assert bare.input_schema == tool.input_schema


@pytest.mark.parametrize("label", HOST_SKILLS)
async def test_a_damaged_user_copy_does_not_stop_the_turn(host_session, tmp_path, label):
    session = host_session(*HOST_SKILLS)
    (write_host_skill(tmp_path / "user", label) / "stats.json").write_text("[]", encoding="utf-8")
    try:
        assert "You are Cowork" in await _taught(session)
        assert session._skill_available(label) is False
    finally:
        await session.close()
