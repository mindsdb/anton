"""Every page check anton makes goes through the host's page checker, when it supplied one."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from anton.core.artifact_editor.checkers import ChainChecker, select_checker
from anton.core.artifact_editor.records import LOG_ENV_VAR
from anton.core.artifact_editor.workspace import ArtifactWorkspace
from anton.core.artifacts import ArtifactStore, html_lint, render_check
from anton.core.artifacts.html_lint import HtmlFinding
from anton.core.artifacts.page_checker import (
    LocalBrowserChecker,
    PageChecker,
    PageCheckRequest,
    RenderServiceChecker,
    environment_checker,
    page_checker_of,
)
from anton.core.artifacts.page_copies import TurnPages
from anton.core.artifacts.render_check import RenderCheckResult
from anton.core.tools import tool_handlers
from anton.core.tools.generate_artifact import fast_static, orchestrator, style, verifiers
from anton.core.tools.generate_artifact.state import BrowserCheck, GenState, VerifyResult
from tests.test_artifact_editor_loop import COLOR_PATCH, PAGE, ScriptedLLM, diff, reply

APP = "http://127.0.0.1:5555"


class HostChecker(PageChecker):
    """A host's checker: it records what it is asked and answers what it is told."""

    def __init__(self, *, renders_preview: bool, findings: list | None = None) -> None:
        self.renders_preview = renders_preview
        self.findings = findings or []
        self.requests: list[PageCheckRequest] = []

    def exists(self, *, sandboxed):
        return True

    def can_load(self, *, sandboxed):
        return True

    def check(self, request):
        self.requests.append(request)
        if self.renders_preview:
            return RenderCheckResult(status="failed" if self.findings else "passed", findings=self.findings)
        return self.findings

    def skip_reason(self, *, sandboxed):
        return "the host's browser is busy"


@pytest.fixture(autouse=True)
def no_browser_in_the_environment(monkeypatch, tmp_path):
    """Nothing to fall back to, so a check that skips the host's checker checks nothing."""
    monkeypatch.delenv(render_check.RENDER_CHECK_ENV_VAR, raising=False)
    monkeypatch.delenv(html_lint.BROWSER_ENV_VAR, raising=False)
    monkeypatch.setenv(LOG_ENV_VAR, str(tmp_path / "record.jsonl"))


@pytest.fixture(params=[True, False], ids=["preview", "browser"])
def checker(request) -> HostChecker:
    return HostChecker(renders_preview=request.param)


def _store(tmp_path: Path) -> tuple[ArtifactStore, str, Path]:
    store = ArtifactStore(tmp_path / "artifacts")
    slug = store.create(name="Sales", description="d", type="html-app").slug
    page = store.root / slug / "index.html"
    page.write_text(PAGE)
    return store, slug, page


# ── Which checker ─────────────────────────────────────────────────────────────


def test_the_environment_names_the_checker_and_the_service_wins(monkeypatch):
    assert isinstance(environment_checker(), LocalBrowserChecker)
    monkeypatch.setenv(html_lint.BROWSER_ENV_VAR, "electron")
    monkeypatch.setenv(render_check.RENDER_CHECK_ENV_VAR, "http://render-check:8000")
    assert isinstance(environment_checker(), RenderServiceChecker)


def test_a_session_uses_its_hosts_checker_and_the_environments_otherwise(make_session, checker):
    assert page_checker_of(make_session(page_checker=checker)) is checker
    assert isinstance(page_checker_of(make_session()), LocalBrowserChecker)
    assert isinstance(page_checker_of(make_session(page_checker="electron")), LocalBrowserChecker)


@pytest.mark.parametrize("target", [{}, {"path": Path("a.html"), "url": APP}])
def test_a_request_names_one_page(target):
    with pytest.raises(ValueError):
        PageCheckRequest(**target)


# ── The checks ────────────────────────────────────────────────────────────────


def _finding(checker: HostChecker):
    if checker.renders_preview:
        return render_check.RenderFinding(kind="console_error", detail="boom", viewport="desktop")
    return HtmlFinding(kind="console_error", detail="boom")


async def test_a_cells_changed_page_is_checked(tmp_path, checker):
    checker.findings = [_finding(checker)]
    store, slug, page = _store(tmp_path)
    before = tool_handlers.snapshot_existing_artifacts(store)
    page.write_text(PAGE + "<!-- changed -->")
    lint = await tool_handlers._check_cell_artifacts(
        SimpleNamespace(page_checker=checker, _scratchpads=None), store=store, before=before,
    )
    assert [r.path for r in checker.requests] == [page]
    assert any("boom" in line for line in lint.messages)


async def test_a_cell_that_changes_only_a_pages_stylesheet_sends_the_page_and_its_copy_from_the_turns_start(tmp_path):
    checker = HostChecker(renders_preview=True)
    store, slug, page = _store(tmp_path)
    (page.parent / "page.css").write_text("body { color: navy }")
    pages = TurnPages()
    session = SimpleNamespace(page_checker=checker, _scratchpads=None, _turn_pages=pages)
    await tool_handlers.capture_turn_pages(session, store)
    before = tool_handlers.snapshot_existing_artifacts(store)
    (page.parent / "page.css").write_text("body { color: teal } p { margin: 0 }")
    await tool_handlers._check_cell_artifacts(session, store=store, before=before)
    assert [(r.path, r.previous_html) for r in checker.requests] == [(page, PAGE)]


async def test_page_copies_are_kept_only_for_a_checker_that_compares(tmp_path, checker):
    store, slug, _ = _store(tmp_path)
    pages = TurnPages()
    await tool_handlers.capture_turn_pages(
        SimpleNamespace(page_checker=checker, _scratchpads=None, _turn_pages=pages), store,
    )
    assert pages.captured is checker.renders_preview


def test_an_unverified_page_gets_its_line_where_the_host_has_a_checker(tmp_path, checker):
    store, slug, _ = _store(tmp_path)
    checks = {tool_handlers.PageKey(slug, "index.html"): "unverified"}
    assert tool_handlers.page_check_lines(store, checks=checks, sandboxed=True) == []
    assert len(tool_handlers.page_check_lines(store, checks=checks, sandboxed=True, page_checker=checker)) == 1


def test_a_generated_page_is_checked(tmp_path, checker):
    checker.findings = [_finding(checker)]
    page = tmp_path / "index.html"
    page.write_text(PAGE)
    live = verifiers.verify_frontend_live(page, cell_sandbox=None, page_checker=checker)
    assert live.status == "failed" and "boom" in live.verdict.errors[0]
    assert [r.path for r in checker.requests] == [page.resolve()]


def test_a_generated_app_is_checked_at_its_address_by_a_browser_only():
    """The render-check service has no address mode yet, so such a checker is not asked."""
    browser, preview = HostChecker(renders_preview=False), HostChecker(renders_preview=True)
    assert verifiers.verify_app_live(APP, cell_sandbox=None, page_checker=browser).ok
    assert [r.url for r in browser.requests] == [APP]
    assert verifiers.verify_app_live(APP, cell_sandbox=None, page_checker=preview) is None
    assert preview.requests == []


@pytest.mark.parametrize("kind", ["html-app", "fullstack-stateless-app"])
async def test_an_edited_page_is_checked(tmp_path, checker, kind):
    (tmp_path / "index.html").write_text(PAGE)

    async def address():
        return APP

    chain = select_checker(kind, live_app_address=address, page_checker=checker)
    result = await ChainChecker(chain.checkers[-1:]).check(
        ArtifactWorkspace(tmp_path, kind=kind, primary="index.html"), ["index.html"],
    )
    assert result.status == "passed"
    (asked,) = checker.requests
    assert (asked.path, asked.url) == ((tmp_path / "index.html", None) if kind == "html-app" else (None, APP))


# ── The session's checker reaches each of them ────────────────────────────────


async def test_the_generator_passes_the_sessions_checker(tmp_path, monkeypatch, checker):
    async def write(**kw):
        (tmp_path / "index.html").write_text(PAGE, encoding="utf-8")
        return {"files_written": ["index.html"], "rounds_used": 1, "summary": "s"}

    monkeypatch.setattr(orchestrator.engine, "_run_loop", write)
    monkeypatch.setattr(orchestrator.verifiers, "verify_frontend", lambda html, **kw: VerifyResult(errors=[]))
    monkeypatch.setattr(orchestrator, "_fit_deck", lambda state, entry: None)
    session = SimpleNamespace(page_checker=checker, _scratchpads=None, _data_vault=None)
    state = GenState(session=session, artifact_type="html-app", artifact_path=tmp_path, slug="page", brief="b")
    await orchestrator._gen_verify_frontend(state)
    assert state.browser_status == "passed" and len(checker.requests) == 1


async def test_the_generator_loads_a_running_app_with_the_sessions_checker(tmp_path):
    checker = HostChecker(renders_preview=False)
    state = GenState(session=SimpleNamespace(page_checker=checker, _scratchpads=None),
                     artifact_type="fullstack-stateless-app", artifact_path=tmp_path, slug="app")
    state.app_url = APP
    assert await orchestrator._verify_app_in_browser(state) is None
    assert state.browser_status == "passed" and [r.url for r in checker.requests] == [APP]


async def test_a_running_app_the_host_could_not_check_says_the_hosts_reason(tmp_path, monkeypatch):
    checker = HostChecker(renders_preview=False)
    monkeypatch.setattr(checker, "check", lambda request: None)
    state = GenState(session=SimpleNamespace(page_checker=checker, _scratchpads=None),
                     artifact_type="fullstack-stateless-app", artifact_path=tmp_path, slug="app")
    state.app_url = APP
    await orchestrator._verify_app_in_browser(state)
    assert state.checks_skipped == [
        "browser load of static/index.html via the running backend: the host's browser is busy"
    ]


async def test_the_fast_static_path_passes_the_sessions_checker(tmp_path, monkeypatch, checker):
    from anton.core.llm.provider import LLMResponse, StreamComplete

    async def stream(**kwargs):
        yield StreamComplete(LLMResponse(content=PAGE))

    seen: list = []
    monkeypatch.setattr(fast_static.verifiers, "verify_frontend", lambda html, **kw: VerifyResult(errors=[]))
    monkeypatch.setattr(fast_static.verifiers, "verify_frontend_live",
                        lambda entry, **kw: seen.append(kw["page_checker"]) or BrowserCheck(status="passed"))
    session = SimpleNamespace(_llm=SimpleNamespace(code_stream=stream), history=[], page_checker=checker)
    state = GenState(session=session, artifact_type="html-app", artifact_path=tmp_path, slug="sales",
                     user_request="Show sales", user_language="English", act_first=True)
    await fast_static.run(state)
    assert seen == [checker]


async def test_a_quick_edit_checks_the_page_with_the_checker_it_is_given(tmp_path, checker):
    from anton.core.artifact_editor import quick

    folder = tmp_path / "sales"
    folder.mkdir()
    (folder / "index.html").write_text(PAGE)
    result = await quick.run_quick_edit(
        folder, "make the heading navy", kind="html-app", llm=ScriptedLLM([reply(diff(COLOR_PATCH))]), checker=None,
        page_checker=checker,
    )
    assert result.status == "applied" and result.check.status == "passed"
    assert [r.path for r in checker.requests] == [folder / "index.html"]


class _Chosen(Exception):
    """Raised by the stub `select_checker`, which is as far as these tests need to go."""


@pytest.fixture
def chosen(monkeypatch):
    seen: list = []

    def choose(kind, **kw):
        seen.append(kw.get("page_checker"))
        raise _Chosen

    monkeypatch.setattr("anton.core.artifact_editor.checkers.select_checker", choose)
    return seen


async def test_an_edit_in_chat_passes_the_sessions_checker(tmp_path, checker, chosen):
    from tests.test_edit_artifact_tool import _artifact, _drive, _session

    session = _session(tmp_path, ScriptedLLM([]), page_checker=checker)
    _, slug = _artifact(tmp_path)
    with pytest.raises(_Chosen):
        await _drive(session, {"slug": slug, "task": "make the heading navy"})
    assert chosen == [checker]


async def test_a_style_repair_passes_the_sessions_checker(tmp_path, checker, chosen):
    (tmp_path / "index.html").write_text(PAGE)
    state = GenState(session=SimpleNamespace(page_checker=checker, _scratchpads=None),
                     artifact_type="html-app", artifact_path=tmp_path, slug="sales")
    with pytest.raises(_Chosen):
        await style._repair(state, ["colour"])
    assert chosen == [checker]
