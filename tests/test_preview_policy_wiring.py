"""A session's preview policy reaches the prompts and checks that build and edit its pages."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from anton.core.artifact_editor.checkers import ChainChecker, StaticChecker, select_checker
from anton.core.artifact_editor.editor import ArtifactEditor
from anton.core.artifact_editor.records import LOG_ENV_VAR
from anton.core.artifact_editor.workspace import ArtifactWorkspace
from anton.core.artifacts.geography_guidance import GEOGRAPHY_MAIN_CHAT_RULE, geography_guidance
from anton.core.artifacts.live_app_slots import SLOTS_ENV_VAR
from anton.core.artifacts.preview_policy import (
    DEFAULT,
    JSDELIVR,
    PagePolicy,
    PreviewPolicy,
    fill_hosts,
    parse_preview_policy,
    preview_policy_json,
)
from anton.core.backends.manager import ScratchpadManager
from anton.core.backends.wire import PREVIEW_POLICY_ENV
from anton.core.llm.provider import LLMResponse, StreamComplete
from anton.core.tools.generate_artifact import component_page, fast_static, orchestrator, prompts
from anton.core.tools.generate_artifact.state import BrowserCheck, GenState, VerifyResult
from anton.core.tools.generate_artifact.verifiers import verify_frontend
from anton.workspace import Workspace
from tests.test_artifact_editor_loop import COLOR_PATCH, PAGE, ScriptedChecker, ScriptedLLM, diff, reply

CDN = "cdn.example.test"
DATA = "data.example.test"
BASE = f"https://{CDN}/npm/"
POLICY = PreviewPolicy(
    static=PagePolicy(script_hosts=(CDN,), connect_hosts=(DATA,)),
    live_app=PagePolicy(script_hosts=(CDN,), style_hosts=(CDN,), connect_hosts=(DATA,)),
)
PROGRAM = "await CoworkPage({title:'Revenue',lang:'en',sections:[{type:'text',title:'T',text:'x'}]});"


@pytest.mark.parametrize("build", [
    lambda: prompts.build_subagent_system_prompt(None, policy=POLICY),
    lambda: prompts.build_subagent_system_prompt(None, presentation=True, policy=POLICY),
    lambda: prompts.build_frontend_system_prompt(None, live_app=True, policy=POLICY),
    lambda: prompts.build_tech_spec_instruction(SimpleNamespace(session=SimpleNamespace(preview_policy=POLICY))),
    lambda: geography_guidance(POLICY),
])
def test_a_generator_prompt_names_the_policys_hosts_and_not_the_default(build):
    text = build()
    assert BASE in text
    assert JSDELIVR not in text and "{library_base}" not in text and "{data_hosts}" not in text


@pytest.mark.parametrize("build", [prompts.build_subagent_system_prompt, prompts.build_frontend_system_prompt])
def test_the_project_rules_are_not_filled_like_the_fixed_prompt(build):
    system = build(None, project_rules="Keep {library_base} as written.", policy=POLICY)
    assert "Keep {library_base} as written." in system


LIVE_CDN = "live.example.test"
SPLIT = PreviewPolicy(
    static=PagePolicy(script_hosts=(CDN,), connect_hosts=(DATA,)),
    live_app=PagePolicy(script_hosts=(LIVE_CDN,), connect_hosts=(LIVE_CDN,),
                        style_hosts=(FONTS := "fonts.example.test",), img_hosts=(IMAGES := "img.example.test",)),
)


def test_a_live_apps_prompt_names_only_the_live_app_hosts():
    system = prompts.build_frontend_system_prompt(None, live_app=True, policy=SPLIT)
    assert f"https://{LIVE_CDN}/npm/" in system and CDN not in system and DATA not in system
    assert f"https://{IMAGES}" in system and f"https://{FONTS}" in system


_SENT_WIDE = {"script_hosts": [CDN, "more.example.test"], "style_hosts": [CDN, FONTS],
              "img_hosts": [CDN, IMAGES], "connect_hosts": [CDN, DATA]}
WIDE = parse_preview_policy({"version": 1, "static": _SENT_WIDE, "live_app": _SENT_WIDE})


def _dashboard_skill() -> str:
    import anton.core.memory
    skill = Path(anton.core.memory.__file__).parent / "builtin_skills" / "build-html-dashboard" / "SKILL.md"
    return fill_hosts(skill.read_text(encoding="utf-8"), WIDE)


@pytest.mark.parametrize("build", [
    lambda: prompts.build_subagent_system_prompt(None, policy=WIDE),
    lambda: prompts.build_frontend_system_prompt(None, policy=WIDE),
    lambda: prompts.build_frontend_system_prompt(None, live_app=True, policy=WIDE),
    _dashboard_skill,
])
def test_every_rule_on_hosts_names_all_the_policy_allows(build):
    text = " ".join(build().split())
    rules = [text[m.start():m.start() + 400] for m in re.finditer("except a data file from|besides the WEB FONTS", text)]
    assert rules and all(f"https://{CDN}/npm/" in rule and f"https://{DATA}/npm/" in rule for rule in rules)
    scripts = "(scripts from `https://more.example.test/` are allowed too)"
    images = f"(images from `https://{CDN}/` or `https://{IMAGES}/` are allowed too)"
    assert scripts in text and images in text
    assert all(scripts in rule for rule in rules if rule.startswith("besides"))
    assert re.search(rf"\(stylesheets from [^)]*`https://{FONTS}/` are allowed too\)", text)
    assert not re.search(r"\{(library_base|data_\w+|more_\w+)\}", text)


def test_the_fast_static_prompt_names_every_host_by_type():
    sentence = fast_static._external_hosts_sentence(WIDE)
    assert "scripts from https://more.example.test/" in sentence
    assert f"stylesheets from https://{CDN}/ or https://{FONTS}/" in sentence
    assert f"pinned data files from https://{DATA}/npm/" in sentence


def test_the_tailwind_check_covers_every_script_host():
    page = '<html><head><script src="https://more.example.test/npm/tailwindcss@4"></script></head><body></body></html>'
    assert any("has no browser build" in e for e in verify_frontend(page, is_fullstack=False, policy=WIDE).errors)


def test_a_live_apps_tailwind_hint_names_the_live_app_library_host():
    page = '<html><head><script src="https://live.example.test/npm/tailwindcss@4"></script></head><body></body></html>'
    errors = verify_frontend(page, is_fullstack=True, live_app=True, policy=SPLIT).errors
    assert any(f"https://{LIVE_CDN}/npm/@tailwindcss/browser@4" in e for e in errors)


def test_a_page_with_no_data_host_is_not_told_of_one():
    policy = PreviewPolicy(static=PagePolicy(script_hosts=(CDN,)), live_app=PagePolicy(script_hosts=(CDN,)))
    for system in (prompts.build_subagent_system_prompt(None, policy=policy),
                   prompts.build_frontend_system_prompt(None, live_app=True, policy=policy)):
        assert "{data_files}" not in system and "data files from ." not in system


def test_the_discovery_prompt_carries_the_geography_recipe_for_the_policy(tmp_path):
    state = GenState(session=SimpleNamespace(preview_policy=POLICY, question_count=0, _scratchpads=None),
                     artifact_type="html-app", artifact_path=tmp_path, slug="globe")
    assert geography_guidance(POLICY) in state.pipeline_system


async def test_the_generator_writes_and_checks_a_page_against_the_sessions_policy(tmp_path, monkeypatch):
    seen: dict = {}

    async def fake_loop(**kw):
        seen["system"] = kw["system"]
        (tmp_path / "index.html").write_text("<html></html>", encoding="utf-8")
        return {"files_written": ["index.html"], "rounds_used": 1, "summary": "s"}

    def fake_verify(html, **kw):
        seen["policy"] = kw.get("policy")
        return VerifyResult(errors=["stop here"])

    monkeypatch.setattr(orchestrator.engine, "_run_loop", fake_loop)
    monkeypatch.setattr(orchestrator.verifiers, "verify_frontend", fake_verify)
    monkeypatch.setattr(orchestrator, "_fit_deck", lambda state, entry: None)
    session = SimpleNamespace(preview_policy=POLICY, _scratchpads=None, _data_vault=None)
    state = GenState(session=session, artifact_type="html-app", artifact_path=tmp_path, slug="page", brief="b")
    await orchestrator._gen_verify_frontend(state)
    assert seen["policy"] is POLICY
    assert BASE in seen["system"] and JSDELIVR not in seen["system"]


async def test_the_fast_path_builds_a_component_page_on_the_policys_library_host(tmp_path, monkeypatch):
    (tmp_path / "observed-data.json").write_text(json.dumps({"revenue": 42}))
    calls = []

    async def stream(**kwargs):
        calls.append(kwargs)
        yield StreamComplete(LLMResponse(content=PROGRAM))

    live: list = []
    monkeypatch.setattr(fast_static.verifiers, "verify_frontend_live",
                        lambda *a, **kw: live.append(kw.get("policy")) or BrowserCheck(status="passed"))
    session = SimpleNamespace(history=[], preview_policy=POLICY, _llm=SimpleNamespace(code_stream=stream))
    state = GenState(session=session, artifact_type="html-app", artifact_path=tmp_path, slug="page", act_first=True)
    assert (await fast_static.run(state))["status"] == "generated"
    assert live == [POLICY]
    assert geography_guidance(POLICY) in calls[0]["system"]
    page = (tmp_path / "index.html").read_text()
    assert BASE in page and JSDELIVR not in page


def test_a_component_page_loads_its_libraries_from_the_base_it_is_given():
    page = component_page.document(PROGRAM, library_base=BASE)
    assert BASE in page and JSDELIVR not in page


def test_the_editor_is_told_the_policys_data_hosts(tmp_path):
    (tmp_path / "index.html").write_text("<html></html>")
    ws = ArtifactWorkspace(tmp_path, kind="html-app")
    editor = ArtifactEditor(ws, object(), None, None, preview_policy=POLICY)
    assert f"no host but {DATA}" in editor.system


@pytest.mark.parametrize(("host", "flagged"), [(DATA, False), (JSDELIVR, True)])
async def test_the_editors_static_check_lets_a_page_call_only_the_policys_data_hosts(tmp_path, host, flagged):
    (tmp_path / "index.html").write_text(
        '<!doctype html><html lang="en"><head><meta name="viewport" content="width=device-width"></head>'
        f"<body><script>fetch('https://{host}/api/v1/prices')</script></body></html>"
    )
    ws = ArtifactWorkspace(tmp_path, kind="html-app")
    chain = select_checker("html-app", preview_policy=POLICY)
    static = ChainChecker([chain.checkers[1]])
    result = await static.check(ws, ["index.html"])
    assert any(f.kind == "data_service" for f in result.findings) is flagged


@pytest.mark.parametrize(("kind", "slots", "allowed", "blocked"), [
    ("fullstack-stateless-app", "http://slot:9000", LIVE_CDN, DATA),
    ("fullstack-stateful-app", "http://slot:9000", LIVE_CDN, DATA),
    ("fullstack-stateless-app", "", DATA, LIVE_CDN),
    ("html-app", "http://slot:9000", DATA, LIVE_CDN),
])
async def test_an_edit_holds_a_live_app_to_its_own_data_hosts(tmp_path, monkeypatch, kind, slots, allowed, blocked):
    monkeypatch.setenv(SLOTS_ENV_VAR, slots)
    for name, host in (("allowed", allowed), ("blocked", blocked)):
        (tmp_path / f"{name}.html").write_text(
            f"<!doctype html><html><body><script>fetch('https://{host}/api/v1/prices')</script></body></html>"
        )
    ws = ArtifactWorkspace(tmp_path, kind=kind, primary="allowed.html")
    editor = ArtifactEditor(ws, object(), None, None, preview_policy=SPLIT)
    assert f"no host but {allowed}" in editor.system and blocked not in editor.system

    static = StaticChecker(node=None, preview_policy=SPLIT)
    assert not (await static.check(ws, ["allowed.html"])).findings
    findings = (await static.check(ws, ["blocked.html"])).findings
    assert [f.kind for f in findings] == ["data_service"] and f"no host but {allowed}" in findings[0].message


async def test_a_sessions_own_system_prompt_names_no_host_its_policy_refuses(make_session):
    system = await make_session(preview_policy=POLICY)._build_system_prompt("hi")
    assert GEOGRAPHY_MAIN_CHAT_RULE in system and JSDELIVR not in system


def _lint_spy(seen: list):
    def lint(path, *, cell_sandbox, hosts=()):
        seen.append(hosts)
        return []
    return lint


def test_the_generators_browser_check_holds_the_page_to_the_policys_hosts(tmp_path, monkeypatch):
    from anton.core.artifacts import html_lint, render_check
    from anton.core.tools.generate_artifact import verifiers

    seen: list = []
    monkeypatch.setattr(render_check, "configured_url", lambda: None)
    monkeypatch.setattr(html_lint, "lint_html", _lint_spy(seen))
    (tmp_path / "index.html").write_text("<html></html>")
    verifiers.verify_frontend_live(tmp_path / "index.html", cell_sandbox=None, policy=POLICY)
    assert seen == [(CDN, DATA)]


def test_a_blocked_request_names_the_hosts_the_page_may_reach():
    from anton.core.artifacts.html_lint import HtmlFinding
    from anton.core.tools.generate_artifact import verifiers

    finding = HtmlFinding(kind="blocked_request", detail="https://other.example.test/x")
    errors = verifiers._browser_verdict([finding], served=False, hosts=(CDN, DATA)).errors
    assert f"https://{CDN} or https://{DATA}" in errors[0] and JSDELIVR not in errors[0]


async def test_the_editors_browser_check_holds_the_page_to_the_policys_hosts(tmp_path, monkeypatch):
    from anton.core.artifacts import html_lint, render_check

    seen: list = []
    monkeypatch.setattr(render_check, "configured_url", lambda: None)
    monkeypatch.setattr(html_lint, "discover_browser", lambda: "/test/electron")
    monkeypatch.setattr(html_lint, "lint_html", _lint_spy(seen))
    (tmp_path / "index.html").write_text("<html></html>")
    chain = select_checker("html-app", preview_policy=POLICY)
    await ChainChecker(chain.checkers[2:]).check(ArtifactWorkspace(tmp_path, kind="html-app"), ["index.html"])
    assert seen == [(CDN, DATA)]


async def test_a_cells_page_check_holds_the_page_to_the_sessions_hosts(tmp_path, monkeypatch):
    from anton.core.tools import tool_handlers

    seen: dict = {}

    def lint(store, before, **kw):
        seen["hosts"] = kw["hosts"]
        return tool_handlers.ArtifactLint()

    async def snapshot(**kw):
        return {}

    monkeypatch.setattr(tool_handlers, "snapshot_cell_artifacts", snapshot)
    monkeypatch.setattr(tool_handlers, "lint_changed_artifact_files", lint)
    session = SimpleNamespace(preview_policy=POLICY, _scratchpads=None)
    store = SimpleNamespace(is_read_only=lambda slug: False)
    await tool_handlers._check_cell_artifacts(session, store=store, before={})
    assert seen["hosts"] == (CDN, DATA)


async def test_the_generators_page_is_loaded_in_a_browser_under_the_sessions_policy(tmp_path, monkeypatch):
    live: list = []

    async def fake_loop(**kw):
        (tmp_path / "index.html").write_text("<html></html>", encoding="utf-8")
        return {"files_written": ["index.html"], "rounds_used": 1, "summary": "s"}

    monkeypatch.setattr(orchestrator.engine, "_run_loop", fake_loop)
    monkeypatch.setattr(orchestrator.verifiers, "verify_frontend", lambda html, **kw: VerifyResult(errors=[]))
    monkeypatch.setattr(orchestrator.verifiers, "verify_frontend_live",
                        lambda entry, **kw: live.append(kw.get("policy")) or BrowserCheck(status="passed"))
    monkeypatch.setattr(orchestrator, "_fit_deck", lambda state, entry: None)
    session = SimpleNamespace(preview_policy=POLICY, _scratchpads=None, _data_vault=None)
    state = GenState(session=session, artifact_type="html-app", artifact_path=tmp_path, slug="page", brief="b")
    await orchestrator._gen_verify_frontend(state)
    assert live == [POLICY]


_SKILL_POLICY = parse_preview_policy({
    "version": 1,
    "static": {"script_hosts": ["static.example.test"], "connect_hosts": ["static.example.test"]},
    "live_app": {"script_hosts": ["live.example.test"], "connect_hosts": ["live.example.test"]},
})


async def _recall(store, label: str) -> str:
    from anton.core.tools.recall_skill import handle_recall_skill

    session = SimpleNamespace(_skill_store=store, _app_backends_reachable=True, preview_policy=_SKILL_POLICY)
    outcome = await handle_recall_skill(session, {"label": label})
    return getattr(outcome, "content", outcome)


async def test_a_recalled_built_in_skill_names_the_sessions_hosts(tmp_path):
    from anton.core.memory.skills import SkillStore

    import anton.core.memory

    store = SkillStore(root=tmp_path / "skills", builtin_root=Path(anton.core.memory.__file__).parent / "builtin_skills")
    page = await _recall(store, "build-html-dashboard")
    backend = await _recall(store, "build-fullstack-backend")

    assert "https://static.example.test/npm/echarts@5.5.1/dist/echarts.min.js" in page
    # Both are filled from the static hosts, which the check on a hand-built page enforces.
    assert "https://static.example.test/npm/" in backend and "live.example.test" not in backend
    for text in (page, backend):
        assert "{library_base}" not in text and "cdn.jsdelivr.net/npm/echarts" not in text


@pytest.mark.parametrize("provenance", ["manual", "builtin"])
async def test_a_projects_own_copy_of_a_skill_is_never_filled(tmp_path, provenance):
    from anton.core.memory.skills import Skill, SkillStore

    store = SkillStore(root=tmp_path / "skills")
    store.save(Skill(
        label="build-html-dashboard", name="Dashboards", description="d",
        declarative_md="Load ECharts from {library_base}echarts@5.5.1/dist/echarts.min.js.",
        created_at="2026-12-21T00:00:00+00:00", provenance=provenance,
    ))
    assert "{library_base}echarts@5.5.1" in await _recall(store, "build-html-dashboard")


async def test_the_fast_static_path_gets_the_skill_as_recalled(tmp_path):
    import anton.core.memory
    from anton.core.memory.skills import SkillStore

    store = SkillStore(root=tmp_path / "skills", builtin_root=Path(anton.core.memory.__file__).parent / "builtin_skills")
    recalled = await _recall(store, "build-html-dashboard")
    session = SimpleNamespace(_skill_store=store, _app_backends_reachable=True, preview_policy=_SKILL_POLICY, history=[
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "recall_skill", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": recalled}]},
    ])

    section, cached = fast_static.recalled_static_skills(session)

    assert cached == {"t1"}
    assert "https://static.example.test/npm/echarts@5.5.1" in section and "{library_base}" not in section


async def test_a_skill_recalled_inside_a_cell_reaches_the_fast_static_path_with_the_policys_hosts(tmp_path):
    import anton.core.memory
    from anton.core.memory.skills import SkillStore

    store = SkillStore(root=tmp_path / "skills", builtin_root=Path(anton.core.memory.__file__).parent / "builtin_skills")
    session = SimpleNamespace(_skill_store=store, _app_backends_reachable=True, preview_policy=_SKILL_POLICY, history=[],
                              _bridge_recalled_skills={"build-html-dashboard"})

    section, _ = fast_static.recalled_static_skills(session)

    assert "https://static.example.test/npm/echarts@5.5.1" in section and "{library_base}" not in section


async def test_a_quick_edit_writes_and_checks_the_page_against_the_policy(tmp_path, monkeypatch):
    from anton.core.artifact_editor import checkers, quick

    monkeypatch.setenv(LOG_ENV_VAR, str(tmp_path / "record.jsonl"))
    seen: list = []
    monkeypatch.setattr(
        checkers, "select_checker", lambda kind, **kw: seen.append(kw["preview_policy"]) or ScriptedChecker("passed"),
    )
    page = tmp_path / "sales"
    page.mkdir()
    (page / "index.html").write_text(PAGE)
    llm = ScriptedLLM([reply(diff(COLOR_PATCH))])
    result = await quick.run_quick_edit(
        page, "make the heading navy", kind="html-app", llm=llm, checker=None, preview_policy=POLICY,
    )
    assert result.status == "applied"
    assert f"no host but {DATA}" in llm.calls[0]["system"]
    assert seen == [POLICY]


IMAGE_POLICY = PreviewPolicy(
    static=PagePolicy(script_hosts=(JSDELIVR,), connect_hosts=(JSDELIVR,), img_hosts=(IMAGES,)),
    live_app=DEFAULT.live_app,
)
CHECK_A_PAGE = f"""
from pathlib import Path
from anton.core.artifacts import report_tools as rt
page = Path("report.html")
rt.save(page, rt.page("Report", rt.Html('<img alt="" src="https://{IMAGES}/logo.png">')))
try:
    rt.check(page)
    print("ALLOWED")
except ValueError as error:
    print("REFUSED", error)
"""


@pytest.mark.parametrize(("policy", "expected"), [(IMAGE_POLICY, "ALLOWED"), (None, "REFUSED")])
async def test_a_cells_report_check_holds_the_page_to_the_sessions_hosts(
    make_session, tmp_path, monkeypatch, policy, expected,
):
    # Neither the host's environment nor a project .env decides the policy.
    stale = preview_policy_json(DEFAULT if policy else IMAGE_POLICY)
    monkeypatch.setenv(PREVIEW_POLICY_ENV, stale)
    session = make_session(
        preview_policy=policy, workspace=Workspace(tmp_path), workspace_env_overlay={PREVIEW_POLICY_ENV: stale},
    )
    try:
        cell = await (await session._scratchpads.get_or_create("report")).execute(CHECK_A_PAGE)
    finally:
        await session._scratchpads.close_all()
    assert cell.error is None, cell.error
    assert cell.stdout.startswith(expected)


async def test_a_runtime_factory_without_the_policy_keyword_still_builds_pads():
    built = []

    def factory(*, name, cells, coding_provider, coding_model, coding_api_key, coding_base_url, workspace_path):
        built.append(name)
        return AsyncMock()

    manager = ScratchpadManager(
        runtime_factory=factory, coding_provider="p", coding_model="m", coding_api_key="", coding_base_url="",
        preview_policy=IMAGE_POLICY,
    )
    await manager.get_or_create("report")
    assert built == ["report"]
