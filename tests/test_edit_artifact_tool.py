"""edit_artifact: the tool, its place in the session, and the routing prompts."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from anton.core.artifact_editor.records import LOG_ENV_VAR
from anton.core.artifacts import ArtifactStore
from anton.core.artifacts.models import DatasourceRef
from anton.core.settings import CoreSettings
from anton.core.tools.edit_artifact import (
    SECTION_ROUTES,
    editor_enabled,
    handle_edit_artifact,
    route_section_to_editor,
)
from anton.core.tools.progress import ToolProgress
from anton.core.tools.registry import ToolOutcome, ToolRegistry
from anton.core.tools.tool_handlers import PageKey, editor_offered

from tests.test_artifact_editor_loop import COLOR_PATCH, PAGE, BAD_PATCH, ScriptedLLM, diff, reply


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv(LOG_ENV_VAR, str(tmp_path / "record.jsonl"))
    monkeypatch.delenv("ANTON_RENDER_CHECK_URL", raising=False)
    monkeypatch.delenv("ANTON_ARTIFACT_EDITOR", raising=False)


def _session(tmp_path, llm, **extra):
    from anton.core.tools.edit_artifact import EDIT_ARTIFACT_TOOL

    registry = ToolRegistry()
    registry.register_tool(EDIT_ARTIFACT_TOOL)
    return SimpleNamespace(
        _workspace=SimpleNamespace(artifacts_dir=tmp_path / "artifacts"), _llm=llm, _settings=None,
        _page_checks={}, _repair_cells={}, _out_of_repairs=set(), _artifacts_touched=set(), _session_id="conv-1",
        _turn_count=0, _failed_views={}, _unverified_findings_listed=set(), tool_registry=registry, **extra,
    )


def _artifact(tmp_path, page=PAGE):
    store = ArtifactStore(tmp_path / "artifacts")
    artifact = store.create(name="Sales", description="sales page", type="html-app", primary="index.html")
    (store.folder_for(artifact.slug) / "index.html").write_text(page)
    return store, artifact.slug


async def _drive(session, tc_input):
    progress, final = [], None
    async for item in handle_edit_artifact(session, tc_input):
        if isinstance(item, ToolProgress):
            progress.append(item.text)
        else:
            final = item
    return progress, final


async def test_edit_lands_in_one_call_and_without_a_browser_says_so_internally_only(tmp_path):
    store, slug = _artifact(tmp_path)
    session = _session(tmp_path, ScriptedLLM([reply(diff(COLOR_PATCH, note="Heading is navy."))]))
    progress, outcome = await _drive(session, {"slug": slug, "task": "make the heading navy"})

    assert isinstance(outcome, ToolOutcome) and outcome.ok is True
    assert "in 1 model call" in outcome.content and "Heading is navy." in outcome.content
    # Honest with the agent, without pushing it to tell the user about browsers.
    assert "could not be checked in a browser from here" in outcome.content
    assert "the user's open viewer reloads with it and shows any errors there" in outcome.content
    assert "Do not bring up checks, verification or browser availability" in outcome.content
    assert "never say the change was tested or verified" in outcome.content
    assert "MUST say" not in outcome.content and "not verified in a browser" not in outcome.content
    assert "color: navy" in (store.folder_for(slug) / "index.html").read_text()
    assert slug in session._artifacts_touched
    # Nothing to report at the end of the turn for a page nobody saw fail.
    assert PageKey(slug, "index.html") not in session._page_checks
    assert any("thought" in line for line in progress)


async def test_an_unverified_edit_of_a_failing_page_replaces_its_failed_record(tmp_path):
    store, slug = _artifact(tmp_path)
    session = _session(tmp_path, ScriptedLLM([reply(diff(COLOR_PATCH))]))
    session._page_checks = {PageKey(slug, "index.html"): "failed"}
    _, outcome = await _drive(session, {"slug": slug, "task": "fix the heading"})
    assert outcome.ok is True
    assert session._page_checks[PageKey(slug, "index.html")] == "unverified"


async def test_failed_edit_puts_the_files_back_and_says_so(tmp_path):
    store, slug = _artifact(tmp_path)
    session = _session(tmp_path, ScriptedLLM([reply(diff(COLOR_PATCH, complete=False)), RuntimeError("boom")]))
    _, outcome = await _drive(session, {"slug": slug, "task": "navy"})
    assert outcome.ok is False and outcome.reason == "edit_not_applied"
    assert "back as it was" in outcome.content
    assert (store.folder_for(slug) / "index.html").read_text() == PAGE
    assert slug not in session._artifacts_touched


async def test_an_answer_changes_nothing(tmp_path):
    store, slug = _artifact(tmp_path)
    session = _session(tmp_path, ScriptedLLM([reply(text="There is no region column.", stop="stop")]))
    _, outcome = await _drive(session, {"slug": slug, "task": "add a region filter"})
    assert outcome.ok is True and "changed nothing" in outcome.content
    assert (store.folder_for(slug) / "index.html").read_text() == PAGE


async def test_repair_of_a_failing_page_spends_a_repair_cell(tmp_path):
    store, slug = _artifact(tmp_path)
    session = _session(tmp_path, ScriptedLLM([reply(diff(COLOR_PATCH))]))
    key = PageKey(slug, "index.html")
    session._page_checks[key] = "failed"
    await _drive(session, {"slug": slug, "task": "fix it"})
    assert session._repair_cells[key] == 1


@pytest.mark.parametrize("tc_input, reason", [
    ({"slug": "", "task": "x"}, "missing_slug"),
    ({"slug": "nope", "task": ""}, "missing_task"),
    ({"slug": "nope", "task": "x"}, "artifact_not_found"),
])
async def test_bad_arguments(tmp_path, tc_input, reason):
    _artifact(tmp_path)
    _, outcome = await _drive(_session(tmp_path, ScriptedLLM([])), tc_input)
    assert outcome.ok is False and outcome.reason == reason


async def test_a_page_out_of_repairs_is_refused(tmp_path):
    _, slug = _artifact(tmp_path)
    session = _session(tmp_path, ScriptedLLM([]))
    session._out_of_repairs.add(PageKey(slug, "index.html"))
    _, outcome = await _drive(session, {"slug": slug, "task": "x"})
    assert outcome.ok is False and outcome.reason == "out_of_repairs"


async def test_rejected_patch_then_fix(tmp_path):
    store, slug = _artifact(tmp_path)
    session = _session(tmp_path, ScriptedLLM([reply(diff(BAD_PATCH)), reply(diff(COLOR_PATCH))]))
    _, outcome = await _drive(session, {"slug": slug, "task": "navy"})
    assert outcome.ok is True and "in 2 model calls" in outcome.content


# ── flag and routing ─────────────────────────────────────────────────


def test_flag(monkeypatch):
    assert editor_enabled(CoreSettings(artifact_editor="on"))
    assert not editor_enabled(CoreSettings(artifact_editor="off"))
    monkeypatch.setenv("ANTON_ARTIFACT_EDITOR", "off")
    assert not editor_enabled(None)
    assert not editor_enabled(CoreSettings())


def test_every_artifacts_section_routes_edits_to_the_editor():
    from anton.core.llm import prompts
    from anton.core.llm.static_artifact_prompt import ARTIFACTS, ARTIFACTS_PUBLISHED_APPS, STATIC_ARTIFACTS

    sections = [ARTIFACTS, STATIC_ARTIFACTS, prompts.ARTIFACTS_PROMPT, prompts.NO_DIRECT_REPORTS_ARTIFACTS_PROMPT,
                prompts.STATIC_ARTIFACTS_PROMPT, prompts.NO_DIRECT_REPORTS_STATIC_ARTIFACTS_PROMPT,
                ARTIFACTS_PUBLISHED_APPS, prompts.ARTIFACTS_PROMPT_PUBLISHED_APPS,
                prompts.NO_DIRECT_REPORTS_ARTIFACTS_PROMPT_PUBLISHED_APPS]
    for section in sections:
        routed = route_section_to_editor(section)
        assert routed != section
        assert "edit_artifact" in routed
        for old, _new in SECTION_ROUTES:
            assert old not in routed


def test_a_data_refresh_is_sent_to_its_skill_wherever_edits_are_routed_to_the_editor():
    from anton.core.llm import prompts
    from anton.core.llm.static_artifact_prompt import ARTIFACTS, ARTIFACTS_PUBLISHED_APPS, STATIC_ARTIFACTS
    from anton.core.tools.edit_artifact import DATA_REFRESH_RULE, EDIT_ARTIFACT_TOOL

    assert 'recall_skill("refresh-artifact-data")' in DATA_REFRESH_RULE
    assert DATA_REFRESH_RULE in EDIT_ARTIFACT_TOOL.prompt
    assert "refresh-artifact-data" in EDIT_ARTIFACT_TOOL.description
    for section in (ARTIFACTS, STATIC_ARTIFACTS, ARTIFACTS_PUBLISHED_APPS, prompts.ARTIFACTS_PROMPT,
                    prompts.STATIC_ARTIFACTS_PROMPT, prompts.ARTIFACTS_PROMPT_PUBLISHED_APPS):
        routed = route_section_to_editor(section)
        if "do not patch in scratchpad" in routed:
            assert DATA_REFRESH_RULE in routed


def _tool_names(session) -> list[str]:
    session._build_tools()
    return [tool.name for tool in session.tool_registry.get_tool_defs()]


async def test_session_offers_the_editor_and_routes_generate(make_session, tmp_path):
    from anton.workspace import Workspace

    workspace = Workspace(tmp_path)
    on = make_session(workspace=workspace, settings=CoreSettings(artifact_editor="on"))
    names = _tool_names(on)
    assert "edit_artifact" in names and "generate_artifact" in names
    generate = next(t for t in on.tool_registry.get_tool_defs() if t.name == "generate_artifact")
    assert "call edit_artifact instead" in generate.description
    assert editor_offered(on)
    prompt = await on._build_system_prompt("make the chart blue")
    assert "edit_artifact(slug, task)" in prompt
    assert "EDITING AN EXISTING ARTIFACT" in prompt

    off = make_session(workspace=workspace, settings=CoreSettings(artifact_editor="off"))
    assert "edit_artifact" not in _tool_names(off)
    assert not editor_offered(off)
    off_prompt = await off._build_system_prompt("make the chart blue")
    assert "edit_artifact" not in off_prompt
    assert "directly in the scratchpad" in off_prompt
    assert "never for plain project files" in prompt


def test_base_artifacts_prompts_keep_plain_project_files_out_of_artifact_tools_without_leaking_editor():
    from anton.core.llm import prompts
    from anton.core.llm.static_artifact_prompt import ARTIFACTS, STATIC_ARTIFACTS

    for section in (
        ARTIFACTS,
        STATIC_ARTIFACTS,
        prompts.ARTIFACTS_PROMPT,
        prompts.NO_DIRECT_REPORTS_ARTIFACTS_PROMPT,
        prompts.STATIC_ARTIFACTS_PROMPT,
        prompts.NO_DIRECT_REPORTS_STATIC_ARTIFACTS_PROMPT,
    ):
        assert "edit_artifact" not in section
        assert "directly in the scratchpad" in section


async def test_browser_check_failed_routes_the_repair_to_the_editor(tmp_path):
    import json

    from anton.core.tools.generate_artifact.state import BrowserCheckFailed
    from anton.core.tools.tool_handlers import _browser_check_failed_outcome

    store, slug = _artifact(tmp_path)
    session = _session(tmp_path, ScriptedLLM([]))
    result = BrowserCheckFailed(page="index.html", findings=("uncaught_exception: boom",), views=(),
                                screenshot=None, error="browser check failed")
    outcome = await _browser_check_failed_outcome(session, store=store, slug=slug,
                                                  folder=store.folder_for(slug), result=result)
    body = json.loads(outcome.content)
    assert "edit_artifact(slug, task)" in body["instruction"]


async def test_the_artifact_may_be_named_instead_of_its_slug(tmp_path):
    store, slug = _artifact(tmp_path)
    session = _session(tmp_path, ScriptedLLM([reply(diff(COLOR_PATCH))]))
    _, outcome = await _drive(session, {"slug": "sales", "task": "navy"})
    assert outcome.ok is True and slug in outcome.content
    assert "color: navy" in (store.folder_for(slug) / "index.html").read_text()


async def test_an_ambiguous_name_lists_the_candidates(tmp_path):
    _artifact(tmp_path)
    _artifact(tmp_path)
    _, outcome = await _drive(_session(tmp_path, ScriptedLLM([])), {"slug": "Sales", "task": "navy"})
    assert outcome.ok is False and "matches several artifacts" in outcome.content


async def test_a_loose_name_finds_the_artifact_and_a_wrong_one_lists_them(tmp_path):
    store, slug = _artifact(tmp_path)
    session = _session(tmp_path, ScriptedLLM([reply(diff(COLOR_PATCH))]))
    _, outcome = await _drive(session, {"slug": "the Sales report", "task": "navy"})
    assert outcome.ok is True
    _, outcome = await _drive(_session(tmp_path, ScriptedLLM([])), {"slug": "Inventory", "task": "navy"})
    assert outcome.ok is False and f"`{slug}` (Sales)" in outcome.content


FULLSTACK_COLOR_PATCH = COLOR_PATCH.replace("@index.html", "@static/index.html")


def _fullstack_artifact(tmp_path):
    store = ArtifactStore(tmp_path / "artifacts")
    artifact = store.create(name="Orders", description="orders app", type="fullstack-stateless-app",
                            primary="static/index.html")
    folder = store.folder_for(artifact.slug)
    (folder / "static").mkdir(parents=True, exist_ok=True)
    (folder / "static" / "index.html").write_text(PAGE)
    (folder / "backend.py").write_text("def total():\n    return 1\n")
    (folder / "requirements.txt").write_text("fastapi\n")
    return store, artifact.slug


def _recording_preview(asked):
    async def preview(slug, timeout_s):
        asked.append(slug)
        return {"status": "passed", "errors": [], "ms": 5}

    return preview


async def test_a_published_only_fullstack_edit_skips_the_preview_and_says_when_it_shows(tmp_path):
    store, slug = _fullstack_artifact(tmp_path)
    asked = []
    session = _session(tmp_path, ScriptedLLM([reply(diff(FULLSTACK_COLOR_PATCH, note="Heading is navy."))]),
                       _app_backends_reachable=False, _preview_checker=_recording_preview(asked))

    _, outcome = await _drive(session, {"slug": slug, "task": "make the heading navy"})

    assert asked == []
    assert isinstance(outcome, ToolOutcome) and outcome.ok is True
    assert "The app's preview shows its published version" in outcome.content
    # Neither the result line nor the internal check line may promise a reloading viewer.
    assert "open viewer" not in outcome.content
    assert "could not be checked in a browser here" in outcome.content
    assert "saved connections" not in outcome.content


async def test_a_published_only_fullstack_edit_with_connections_mentions_the_approval(tmp_path):
    store, slug = _fullstack_artifact(tmp_path)
    store.update(slug, datasources=[DatasourceRef(engine="postgres", name="sales")])
    asked = []
    session = _session(tmp_path, ScriptedLLM([reply(diff(FULLSTACK_COLOR_PATCH))]),
                       _app_backends_reachable=False, _preview_checker=_recording_preview(asked))

    _, outcome = await _drive(session, {"slug": slug, "task": "make the heading navy"})

    assert asked == []
    assert "This app uses saved connections." in outcome.content


async def test_a_published_only_html_edit_still_asks_the_preview(tmp_path, monkeypatch):
    # A local Electron would pass first and the chain would stop before the preview.
    monkeypatch.delenv("ANTON_HTML_LINT_BROWSER", raising=False)
    store, slug = _artifact(tmp_path)
    asked = []

    async def preview(checked_slug, timeout_s):
        asked.append(checked_slug)
        return {"status": "passed", "errors": [], "ms": 5}

    session = _session(tmp_path, ScriptedLLM([reply(diff(COLOR_PATCH))]),
                       _app_backends_reachable=False, _preview_checker=preview)

    _, outcome = await _drive(session, {"slug": slug, "task": "make the heading navy"})

    assert asked == [slug]
    assert "The app's preview shows its published version" not in outcome.content


def test_the_editor_sends_a_rename_to_update_artifact():
    from anton.core.tools.edit_artifact import EDIT_ARTIFACT_PROMPT, EDIT_ARTIFACT_TOOL, RENAME_HINT
    from anton.core.tools.tool_defs import LEAN_TOOL_DESCRIPTIONS

    assert RENAME_HINT in EDIT_ARTIFACT_TOOL.description
    assert RENAME_HINT in EDIT_ARTIFACT_PROMPT
    assert "update_artifact" in LEAN_TOOL_DESCRIPTIONS["edit_artifact"]


def test_every_artifacts_section_with_the_editor_names_the_rename():
    from anton.core.llm import prompts
    from anton.core.tools.edit_artifact import RENAME_HINT
    from anton.core.llm.static_artifact_prompt import ARTIFACTS, ARTIFACTS_PUBLISHED_APPS, STATIC_ARTIFACTS

    sections = [ARTIFACTS, STATIC_ARTIFACTS, prompts.ARTIFACTS_PROMPT, prompts.NO_DIRECT_REPORTS_ARTIFACTS_PROMPT,
                prompts.STATIC_ARTIFACTS_PROMPT, prompts.NO_DIRECT_REPORTS_STATIC_ARTIFACTS_PROMPT,
                ARTIFACTS_PUBLISHED_APPS, prompts.ARTIFACTS_PROMPT_PUBLISHED_APPS,
                prompts.NO_DIRECT_REPORTS_ARTIFACTS_PROMPT_PUBLISHED_APPS]
    for section in sections:
        assert RENAME_HINT in route_section_to_editor(section)


async def test_an_edit_of_a_staged_artifact_does_not_ask_the_preview(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTON_HTML_LINT_BROWSER", raising=False)
    staging = tmp_path / "ws" / ".anton" / "artifact-staging"
    store = ArtifactStore(tmp_path / "artifacts", staging_root=staging)
    slug = store.create(name="Sales", description="sales page", type="html-app", primary="index.html").slug
    (store.folder_for(slug) / "index.html").write_text(PAGE)
    asked = []
    session = _session(tmp_path, ScriptedLLM([reply(diff(COLOR_PATCH))]),
                       _preview_checker=_recording_preview(asked), _artifact_staging_root=staging)

    _, outcome = await _drive(session, {"slug": slug, "task": "make the heading navy"})

    assert asked == []
    assert isinstance(outcome, ToolOutcome) and outcome.ok is True
    assert "color: navy" in (staging / slug / "index.html").read_text()


async def test_an_edit_of_a_shared_artifact_still_asks_the_preview_in_a_staging_turn(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTON_HTML_LINT_BROWSER", raising=False)
    store, slug = _artifact(tmp_path)
    asked = []
    session = _session(tmp_path, ScriptedLLM([reply(diff(COLOR_PATCH))]),
                       _preview_checker=_recording_preview(asked),
                       _artifact_staging_root=tmp_path / "ws" / ".anton" / "artifact-staging")

    _, outcome = await _drive(session, {"slug": slug, "task": "make the heading navy"})

    assert asked == [slug]
    assert outcome.ok is True


def test_a_whole_page_redesign_is_a_rebuild_not_an_edit():
    """A redesign sent to the editor came back as narrow patches on the old
    layout. Parts go to edit_artifact; the whole page is rebuilt."""
    from anton.core.tools.edit_artifact import EDIT_ARTIFACT_PROMPT, EDIT_ARTIFACT_TOOL, _GENERATE_EDIT_WITH_EDITOR

    assert 'A whole-page redesign, new structure or "match <site>" is a rebuild' in EDIT_ARTIFACT_PROMPT
    assert "unless asked" not in EDIT_ARTIFACT_PROMPT
    assert "not a whole-page redesign" in EDIT_ARTIFACT_TOOL.description
    assert "(a whole-page redesign)" in _GENERATE_EDIT_WITH_EDITOR


@pytest.mark.parametrize("status", ["passed", "unverified"])
@pytest.mark.parametrize("refresh_repair", [None, False, True])
async def test_only_explicit_refresh_repairs_receive_data_verification_instructions(
    tmp_path, monkeypatch, status, refresh_repair,
):
    from anton.core.artifact_editor.checkers import CheckResult

    class Checker:
        async def check(self, ws, changed):
            return CheckResult(status=status, channel="electron")

    monkeypatch.setattr("anton.core.artifact_editor.checkers.select_checker", lambda *a, **kw: Checker())
    store, slug = _artifact(tmp_path)
    session = _session(tmp_path, ScriptedLLM([reply(diff(COLOR_PATCH))]))
    args = {"slug": slug, "task": "make the heading navy"}
    if refresh_repair is not None:
        args["refresh_repair"] = refresh_repair
    _, outcome = await _drive(session, args)
    assert outcome.ok
    assert "color: navy" in (store.folder_for(slug) / "index.html").read_text()
    # Skill identity checks dispatch without coupling the test to its prose.
    assert ("refresh-artifact-data" in outcome.content) is (refresh_repair is True)
