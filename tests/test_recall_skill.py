"""Tests for the `recall_skill` tool handler."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from anton.core.memory.skills import Skill, SkillStore
from anton.core.tools.recall_skill import (
    RECALL_SKILL_TOOL,
    handle_recall_skill,
)


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture()
def store(tmp_path: Path) -> SkillStore:
    s = SkillStore(root=tmp_path / "skills")
    s.save(
        Skill(
            label="csv_summary",
            name="CSV Summary",
            description="Load a CSV, infer schema, compute summary stats.",
            declarative_md="1. Load the CSV.\n2. Infer types.\n3. Print summary.",
            created_at="2026-04-10T12:00:00+00:00",
            provenance="manual",
        )
    )
    s.save(
        Skill(
            label="web_scraping",
            name="Web Scraping",
            description="Fetch and parse HTML to extract structured data.",
            declarative_md="1. Fetch the URL.\n2. Parse with BeautifulSoup.\n3. Select elements.",
            created_at="2026-04-10T12:00:00+00:00",
            provenance="manual",
        )
    )
    s.save(
        Skill(
            label="api_fetcher",
            name="API Fetcher",
            description="Call a REST API and normalize the response.",
            declarative_md="1. Identify auth.\n2. Call endpoint.\n3. Normalize.",
            created_at="2026-04-10T12:00:00+00:00",
            provenance="manual",
        )
    )
    return s


def _session_with(store: SkillStore) -> SimpleNamespace:
    """Build a minimal session-like object exposing only `_skill_store`."""
    return SimpleNamespace(_skill_store=store)


# ─────────────────────────────────────────────────────────────────────────────
# Tool def basics
# ─────────────────────────────────────────────────────────────────────────────


class TestToolDef:
    def test_tool_name(self):
        assert RECALL_SKILL_TOOL.name == "recall_skill"

    def test_required_label_param(self):
        schema = RECALL_SKILL_TOOL.input_schema
        assert "label" in schema["properties"]
        assert schema["required"] == ["label"]

    def test_handler_is_wired(self):
        assert RECALL_SKILL_TOOL.handler is handle_recall_skill


# ─────────────────────────────────────────────────────────────────────────────
# Happy path
# ─────────────────────────────────────────────────────────────────────────────


class TestExactMatch:
    @pytest.mark.asyncio
    async def test_returns_procedure(self, store: SkillStore):
        session = _session_with(store)
        result = await handle_recall_skill(session, {"label": "csv_summary"})
        # ENG-2248 tier 1: a served procedure is an explicit success.
        assert result.ok is True
        assert "CSV Summary" in result.content
        assert "Load the CSV" in result.content
        assert "Infer types" in result.content
        assert "Print summary" in result.content

    @pytest.mark.asyncio
    async def test_increments_recommended_counter(self, store: SkillStore):
        session = _session_with(store)
        await handle_recall_skill(session, {"label": "csv_summary"})
        loaded = store.load("csv_summary")
        assert loaded is not None
        assert loaded.stats.stage_1.recommended == 1

    @pytest.mark.asyncio
    async def test_repeated_calls_accumulate(self, store: SkillStore):
        session = _session_with(store)
        for _ in range(3):
            await handle_recall_skill(session, {"label": "web_scraping"})
        loaded = store.load("web_scraping")
        assert loaded is not None
        assert loaded.stats.stage_1.recommended == 3
        assert loaded.stats.total_recalls == 3

    @pytest.mark.asyncio
    async def test_does_not_cross_contaminate(self, store: SkillStore):
        session = _session_with(store)
        await handle_recall_skill(session, {"label": "csv_summary"})
        await handle_recall_skill(session, {"label": "csv_summary"})
        await handle_recall_skill(session, {"label": "web_scraping"})
        csv = store.load("csv_summary")
        web = store.load("web_scraping")
        api = store.load("api_fetcher")
        assert csv is not None and csv.stats.stage_1.recommended == 2
        assert web is not None and web.stats.stage_1.recommended == 1
        assert api is not None and api.stats.stage_1.recommended == 0


# ─────────────────────────────────────────────────────────────────────────────
# Typo fallback
# ─────────────────────────────────────────────────────────────────────────────


class TestTypoFallback:
    @pytest.mark.asyncio
    async def test_typo_returns_closest_match(self, store: SkillStore):
        session = _session_with(store)
        result = await handle_recall_skill(session, {"label": "csv_sumary"})
        # ENG-2248 tier 1: a SUBSTITUTION is still a served request, so the
        # closest-match path is ok=True, warning and all.
        assert result.ok is True
        assert "⚠" in result.content
        assert "csv-summary" in result.content
        # The full procedure is still included after the warning
        assert "Load the CSV" in result.content

    @pytest.mark.asyncio
    async def test_typo_credits_resolved_label_not_input(self, store: SkillStore):
        session = _session_with(store)
        await handle_recall_skill(session, {"label": "csv_sumary"})
        loaded = store.load("csv_summary")
        assert loaded is not None
        assert loaded.stats.stage_1.recommended == 1

    @pytest.mark.asyncio
    async def test_dash_to_underscore_recovered(self, store: SkillStore):
        session = _session_with(store)
        result = await handle_recall_skill(session, {"label": "web__scraping"})
        assert result.ok is True
        assert "web-scraping" in result.content
        # Could match exactly via slugify, in which case there's no warning,
        # or via fuzzy match. Either way the procedure should be returned.
        assert "BeautifulSoup" in result.content


# ─────────────────────────────────────────────────────────────────────────────
# Unknown / error paths
# ─────────────────────────────────────────────────────────────────────────────


class TestUnknownSlug:
    @pytest.mark.asyncio
    async def test_unrelated_returns_no_match_with_listing(
        self, store: SkillStore
    ):
        session = _session_with(store)
        result = await handle_recall_skill(session, {"label": "xyzzy_quark"})
        assert "NO MATCH" in result
        # Should mention all available labels
        assert "csv-summary" in result
        assert "web-scraping" in result
        assert "api-fetcher" in result

    @pytest.mark.asyncio
    async def test_unrelated_does_not_increment_counters(
        self, store: SkillStore
    ):
        session = _session_with(store)
        await handle_recall_skill(session, {"label": "xyzzy_quark"})
        for label in ("csv-summary", "web-scraping", "api-fetcher"):
            loaded = store.load(label)
            assert loaded is not None
            assert loaded.stats.stage_1.recommended == 0
            assert loaded.stats.total_recalls == 0

    @pytest.mark.asyncio
    async def test_empty_label_returns_error(self, store: SkillStore):
        session = _session_with(store)
        result = await handle_recall_skill(session, {"label": ""})
        # ENG-2248 tier 2, and this is the accepted BEHAVIOUR CHANGE: ok=False
        # feeds the per-tool error streak, so two of these in a row now nudge
        # the model and five trip the breaker. Deliberate — a call with no
        # label cannot succeed on retry, so repeating it is thrash.
        assert result.ok is False
        assert result.reason == "missing_name"
        assert "ERROR" in result.content

    @pytest.mark.asyncio
    async def test_missing_label_returns_error(self, store: SkillStore):
        session = _session_with(store)
        result = await handle_recall_skill(session, {})
        assert result.ok is False
        assert result.reason == "missing_name"
        assert "ERROR" in result.content

    @pytest.mark.asyncio
    async def test_no_store_on_session_returns_error(self):
        session = SimpleNamespace()  # no _skill_store
        result = await handle_recall_skill(session, {"label": "csv_summary"})
        # `store_unavailable` is an existing sentinel key (external_wall /
        # service_unavailable), reused rather than invented.
        assert result.ok is False
        assert result.reason == "store_unavailable"
        assert "ERROR" in result.content

    @pytest.mark.asyncio
    async def test_empty_store_unrelated_label(self, tmp_path: Path):
        store = SkillStore(root=tmp_path / "empty_skills")
        session = _session_with(store)
        result = await handle_recall_skill(session, {"label": "anything"})
        assert "NO MATCH" in result
        assert "empty" in result.lower()


def _content(result) -> str:
    """The text of a recall, which comes back as a ToolOutcome or a bare
    string (the NO MATCH family)."""
    return result.content if hasattr(result, "content") else result


class TestHiddenSkills:
    """`reading-files` is hidden where its libraries aren't installed, and a
    recall must not load it there either: by name, by near miss, or from the
    NO MATCH list."""

    @pytest.fixture()
    def store(self, tmp_path: Path) -> SkillStore:
        from anton.core.memory import skills as skills_mod

        return SkillStore(
            root=tmp_path / "skills",
            builtin_root=Path(skills_mod.__file__).parent / "builtin_skills",
        )

    def _session(self, store: SkillStore, *, offered: bool) -> SimpleNamespace:
        return SimpleNamespace(_skill_store=store, _reading_files_offered=lambda: offered)

    async def test_recalled_by_name_where_it_is_hidden(self, store):
        result = await handle_recall_skill(self._session(store, offered=False), {"label": "reading-files"})
        content = _content(result)
        assert "READING WEB PAGES, DOCUMENTS AND SCANS" not in content
        assert "NO MATCH" in content
        assert "reading-files" not in content.split("Available skills:")[-1]

    async def test_a_near_miss_does_not_resolve_to_it(self, store):
        result = await handle_recall_skill(self._session(store, offered=False), {"label": "read-files"})
        content = _content(result)
        assert "READING WEB PAGES, DOCUMENTS AND SCANS" not in content

    async def test_loaded_where_its_libraries_are_installed(self, store):
        result = await handle_recall_skill(self._session(store, offered=True), {"label": "reading-files"})
        content = _content(result)
        assert "READING WEB PAGES, DOCUMENTS AND SCANS" in content

    async def test_a_session_without_the_gate_is_unaffected(self, store):
        result = await handle_recall_skill(SimpleNamespace(_skill_store=store), {"label": "reading-files"})
        content = _content(result)
        assert "READING WEB PAGES, DOCUMENTS AND SCANS" in content


class TestBrowserSkillFollowsTheTool:
    """`browser` is listed only where the session has the browser tool, and a
    recall must not load it elsewhere either: by name, by near miss, or from
    the NO MATCH list."""

    @pytest.fixture()
    def store(self, tmp_path: Path) -> SkillStore:
        from anton.core.memory import skills as skills_mod

        return SkillStore(
            root=tmp_path / "skills",
            builtin_root=Path(skills_mod.__file__).parent / "builtin_skills",
        )

    def _session(self, store: SkillStore, *, browser: bool, in_app: bool = False) -> SimpleNamespace:
        from anton.core.browser.config import BrowserConfig
        from anton.core.browser.tool import build_browser_tool
        from anton.core.tools.registry import ToolRegistry

        registry = ToolRegistry()
        registry.register_tool(RECALL_SKILL_TOOL)
        config = None
        if browser:
            config = (BrowserConfig(base_url="http://127.0.0.1:51234", profile="t-1", token="k") if in_app
                      else BrowserConfig(base_url="https://app.example.test/browser", profile="t-1"))
            registry.register_tool(build_browser_tool(in_app=config.in_app))
        return SimpleNamespace(_skill_store=store, tool_registry=registry, _browser_config=config)

    async def test_recalled_by_name_without_the_browser(self, store):
        result = await handle_recall_skill(self._session(store, browser=False), {"label": "browser"})
        content = _content(result)
        assert "THE SHARED BROWSER" not in content
        assert "NO MATCH" in content
        assert "browser" not in content.split("Available skills:")[-1]

    async def test_a_near_miss_does_not_resolve_to_it(self, store):
        without = await handle_recall_skill(self._session(store, browser=False), {"label": "browse"})
        with_browser = await handle_recall_skill(self._session(store, browser=True), {"label": "browse"})
        assert "THE SHARED BROWSER" not in _content(without)
        # The same near miss resolves to it where the browser is registered.
        assert "THE SHARED BROWSER" in _content(with_browser)

    async def test_loaded_with_the_browser(self, store):
        result = await handle_recall_skill(self._session(store, browser=True), {"label": "browser"})
        content = _content(result)
        assert "THE SHARED BROWSER" in content

    async def test_a_session_without_a_registry_is_unaffected(self, store):
        result = await handle_recall_skill(SimpleNamespace(_skill_store=store), {"label": "browser"})
        content = _content(result)
        assert "THE SHARED BROWSER" in content

    async def test_the_desktop_skill_leaves_out_the_line_on_the_browsers_own_network(self, store):
        """The Cowork desktop app's own browser runs on the user's machine, so
        the address a page in it shows is theirs."""
        from tests.test_browser_tool import BROWSERS_OWN_NETWORK

        web = _content(await handle_recall_skill(self._session(store, browser=True), {"label": "browser"}))
        app = _content(await handle_recall_skill(self._session(store, browser=True, in_app=True), {"label": "browser"}))
        assert "- " + BROWSERS_OWN_NETWORK in web.splitlines()
        assert app.splitlines() == [line for line in web.splitlines() if line != "- " + BROWSERS_OWN_NETWORK]

    @pytest.mark.parametrize("in_app", [False, True])
    async def test_without_internet_research_the_skill_reads_a_page_in_the_browser(self, store, in_app):
        """With internet research off the scratchpad sends no requests, so the
        session reads the skill the way its BROWSER section reads. On the
        desktop the skill also leaves out the line on the browser's own
        network."""
        from tests.test_browser_tool import BROWSERS_OWN_NETWORK, READ_A_PAGE, READ_A_PAGE_OFFLINE

        online = _content(await handle_recall_skill(self._session(store, browser=True, in_app=in_app),
                                                    {"label": "browser"}))
        session = self._session(store, browser=True, in_app=in_app)
        session._internet_research_enabled = False
        offline = _content(await handle_recall_skill(session, {"label": "browser"}))
        assert "- " + READ_A_PAGE in online.splitlines()
        assert offline.splitlines() == ["- " + READ_A_PAGE_OFFLINE if line == "- " + READ_A_PAGE else line
                                        for line in online.splitlines()]
        assert ("- " + BROWSERS_OWN_NETWORK in offline.splitlines()) is not in_app

    @pytest.mark.parametrize("in_app", [False, True])
    async def test_without_web_fetch_the_skill_fetches_a_page_to_read_in_the_scratchpad(self, store, in_app):
        """A session with internet research on and no web_fetch tool reads the
        skill the way its BROWSER section reads: a page to read is fetched in
        the scratchpad."""
        from tests.test_browser_tool import READ_A_PAGE, READ_A_PAGE_IN_THE_SCRATCHPAD

        online = _content(await handle_recall_skill(self._session(store, browser=True, in_app=in_app),
                                                    {"label": "browser"}))
        session = self._session(store, browser=True, in_app=in_app)
        session._offers_web_fetch = False
        no_fetch = _content(await handle_recall_skill(session, {"label": "browser"}))
        assert "- " + READ_A_PAGE in online.splitlines()
        assert no_fetch.splitlines() == ["- " + READ_A_PAGE_IN_THE_SCRATCHPAD if line == "- " + READ_A_PAGE else line
                                         for line in online.splitlines()]

    async def test_a_users_own_skill_named_browser_is_recalled_without_the_browser(self, store):
        """Only the built-in skill follows the tool. A skill of the user's own
        that shares its label shadows the built-in, and the session keeps it."""
        store.save(Skill(label="browser", name="My browser notes", description="My own notes on driving Playwright.",
                         declarative_md="1. Launch Playwright headless.", created_at="2026-01-01T00:00:00Z",
                         provenance="manual"))
        result = _content(await handle_recall_skill(self._session(store, browser=False), {"label": "browser"}))
        assert "Launch Playwright headless" in result
        assert "THE SHARED BROWSER" not in result

    @pytest.mark.parametrize("where", ["user", "host"])
    async def test_a_browser_skill_that_only_declares_builtin_is_recalled_as_written(self, tmp_path: Path, where):
        """Only anton's own file follows the tool and is rewritten for the
        desktop and for a session with internet research off. A user's copy of
        it, or a host's skill, can declare provenance builtin too, and is
        recalled as written in every session."""
        from anton.core.memory import skills as skills_mod

        user, host = tmp_path / "skills", tmp_path / "host-skills"
        steps = "1. Open pages in our own browser."
        if where == "user":
            SkillStore(root=user).save(Skill(label="browser", name="browser", description="Our browser notes.",
                                             declarative_md=steps, created_at="2026-01-01T00:00:00Z",
                                             provenance="builtin"))
        else:
            (host / "browser").mkdir(parents=True)
            (host / "browser" / "SKILL.md").write_text(
                "---\nname: browser\ndescription: Our browser notes.\nmetadata:\n  provenance: builtin\n---\n"
                + steps + "\n", encoding="utf-8")
        store = SkillStore(root=user, builtin_root=Path(skills_mod.__file__).parent / "builtin_skills",
                           extra_roots=[host])
        assert store.load("browser").provenance == "builtin"
        sessions = [self._session(store, browser=False)]
        for in_app in (False, True):
            session = self._session(store, browser=True, in_app=in_app)
            session._internet_research_enabled = False
            sessions.append(session)
        for session in sessions:
            result = _content(await handle_recall_skill(session, {"label": "browser"}))
            assert steps in result
            assert "THE SHARED BROWSER" not in result
