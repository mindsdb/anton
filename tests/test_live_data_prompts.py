"""A request for live data gets a backend that polls, or an honest snapshot (ENG-5126).

A page in the preview and once published reaches no host but jsDelivr, so a
"real-time stock dashboard" that fetched prices from the browser showed
nothing in either place.
"""
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from anton.core.artifacts import html_lint
from anton.core.artifacts.live_data_guidance import (
    LIVE_DATA_AGENT,
    LIVE_DATA_AGENT_PUBLISHED,
    LIVE_DATA_AGENT_STATIC,
    LIVE_DATA_BACKEND,
    LIVE_DATA_CHOICE,
    LIVE_DATA_PAGE,
    LIVE_DATA_POLLING,
    data_service_in_page,
)
from anton.core.llm.prompt_builder import ChatSystemPromptBuilder, SystemPromptContext
from anton.core.tools.generate_artifact import observed_data, prompts, verifiers
from anton.core.tools.generate_artifact.state import GenState


def _agent_prompt(*, fullstack_offered, app_backends_reachable=True):
    return ChatSystemPromptBuilder().build(
        conversation_started="2026-12-06", system_prompt_context=SystemPromptContext(),
        proactive_dashboards=True, direct_reports=True, fullstack_offered=fullstack_offered,
        app_backends_reachable=app_backends_reachable, output_dir="/tmp/artifacts",
        tool_defs=[], skill_store=None, project_context="A project",
    )


@pytest.mark.parametrize(("fullstack_offered", "reachable", "expected"), [
    (True, True, LIVE_DATA_AGENT),
    (True, False, LIVE_DATA_AGENT_PUBLISHED),
    (False, True, LIVE_DATA_AGENT_STATIC),
])
def test_the_agent_learns_what_live_can_mean_where_it_runs(fullstack_offered, reachable, expected):
    system = _agent_prompt(fullstack_offered=fullstack_offered, app_backends_reachable=reachable)
    assert system.count(expected) == 1
    assert (LIVE_DATA_AGENT_STATIC in system) is (not fullstack_offered)
    assert ("runs once published" in system) is (fullstack_offered and not reachable)


def test_with_a_backend_live_data_goes_to_a_polling_fullstack_app_and_never_fakes():
    assert '`type="fullstack-stateless-app"`' in LIVE_DATA_AGENT
    assert "until then its preview shows those values" in LIVE_DATA_AGENT_PUBLISHED
    for text in (LIVE_DATA_AGENT, LIVE_DATA_AGENT_STATIC):
        assert "never fake updates" in text.lower()
        assert "time and source" in text
        # Single-call mode lets the generator gather: the agent is never told to fetch first.
        assert "scratchpad" not in text
    assert "runs no app backends" in LIVE_DATA_AGENT_STATIC
    assert "fullstack" not in LIVE_DATA_AGENT_STATIC
    assert len(LIVE_DATA_AGENT_STATIC) < 450 and len(LIVE_DATA_AGENT) < 450


def test_the_html_app_writer_labels_snapshots_and_the_fullstack_writer_polls(tmp_path):
    html = prompts.build_subagent_system_prompt(tmp_path)
    frontend = prompts.build_frontend_system_prompt(tmp_path)
    assert html.count(LIVE_DATA_PAGE) == 1 and LIVE_DATA_POLLING not in html
    # A fullstack frontend gets one LIVE DATA rule: polling its own backend.
    assert frontend.count(LIVE_DATA_POLLING) == 1 and LIVE_DATA_PAGE not in frontend
    assert frontend.count("- LIVE DATA:") == 1
    assert "Data as of" in LIVE_DATA_PAGE
    assert "never calls outside hosts itself; it polls its own\n  backend" in LIVE_DATA_POLLING


def test_a_live_fullstack_page_starts_from_the_snapshot_it_was_given(tmp_path):
    """So it shows numbers in a preview before the app is published (ENG-5126)."""
    assert "Pass any current values you already have in `known_data`" in LIVE_DATA_AGENT
    frontend = " ".join(prompts.build_frontend_system_prompt(tmp_path).split())
    assert "except the snapshot of a live view" in frontend
    assert "a preview that has no backend" in frontend
    assert "except the snapshot of a live view" not in prompts.build_subagent_system_prompt(tmp_path)


def test_the_backend_caches_briefly_and_says_when_it_fetched(tmp_path):
    system = prompts.build_backend_system_prompt(tmp_path, stateless=True)
    assert system.count(LIVE_DATA_BACKEND) == 1
    assert "fetched_at" in LIVE_DATA_BACKEND
    # The stateless rules carry the same exception, so the prompt doesn't fight itself.
    assert "one\n  exception: LIVE DATA's 10-30 s copy" in system
    assert "beyond LIVE DATA's short copy" in system
    assert "is the one exception" in prompts._API_SPEC_STATELESS


@pytest.mark.parametrize("fullstack_offered", [True, False])
def test_gathering_picks_a_backend_for_live_data_only_where_one_is_offered(tmp_path, fullstack_offered):
    session = AsyncMock(question_count=0, _fullstack_offered=fullstack_offered)
    state = GenState(session=session, artifact_type="html-app", artifact_path=tmp_path, slug="nvda",
                     user_request="Build a real-time NVIDIA stock dashboard")
    assert (LIVE_DATA_CHOICE in state.pipeline_system) is fullstack_offered


def test_the_local_browser_check_fails_a_page_that_calls_another_host():
    """Desktop loaded pages without the preview's policy, so a page that fetched
    a market API passed here and showed nothing in the preview."""
    findings = html_lint._findings_from_result(
        {"blockedRequests": [{"url": "https://query1.finance.yahoo.com/v8/finance/chart/NVDA"}]}
    )
    assert [f.kind for f in findings] == ["blocked_request"]
    verdict = verifiers._browser_verdict(findings, served=False)
    assert verdict.errors and "broke the app preview's content security policy" in verdict.errors[0]
    assert "query1.finance.yahoo.com" in verdict.errors[0]


def test_the_runner_blocks_other_hosts_only_for_a_static_page():
    runner = (Path(html_lint.__file__).parent / "_html_lint_runner.js").read_text()
    assert "if (staticPage && isWeb && !isLoopback && !allowedHosts.includes(url.hostname))" in runner
    assert "result.blockedRequests.push" in runner
    # Websockets to another host are blocked too; data: and blob: never are.
    assert "['http:', 'https:', 'ws:', 'wss:'].includes(url.protocol)" in runner


@pytest.mark.parametrize("builder", [prompts.build_subagent_system_prompt, prompts.build_frontend_system_prompt])
def test_each_rule_starts_on_its_own_line(builder, tmp_path):
    """GEOGRAPHY_GUIDANCE ends without a newline; the next item was glued to it."""
    system = builder(tmp_path)
    assert "\n- LIVE DATA:" in system and "\n- CRAFT:" in system
    assert not re.search(r"[^\n]- (LIVE DATA|CRAFT):", system)


def test_the_html_app_prompt_still_says_nothing_of_servers(tmp_path):
    system = prompts.build_subagent_system_prompt(tmp_path).lower()
    assert "fullstack" not in system and "backend" not in system and "api(" not in system


@pytest.mark.parametrize(("script", "flagged"), [
    ("const URL = 'https://api.coingecko.com/api/v3/simple/price?ids=bitcoin';", True),
    ("const u = `https://query1.finance.yahoo.com/v8/finance/chart/${t}`;", True),
    ("new WebSocket('wss://stream.binance.com:9443/ws/btcusdt@trade');", True),
    ("a.href = 'https://www.coingecko.com/en/coins/bitcoin';", False),
    ("fetch('https://cdn.jsdelivr.net/npm/world-atlas@2.0.2/countries-110m.json');", False),
    ("fetch(api('/api/quote'));", False),
])
def test_a_page_that_calls_a_data_service_from_the_browser_fails(script, flagged):
    """ENG-5126: a BTC deck polled CoinGecko from the browser and showed nothing."""
    html = ('<!doctype html><html><head><meta name="viewport" content="width=device-width, '
            f'initial-scale=1.0"></head><body><p>BTC</p><script>{script}</script></body></html>')
    errors = verifiers.verify_frontend(html, is_fullstack=False).errors
    assert any("A data service is called from the browser" in e for e in errors) is flagged


def test_a_source_url_in_the_host_bound_data_is_not_a_browser_call():
    """The host embeds the gathered data with its source; the writer can't remove it, so flagging it failed every build."""
    page = ('<!doctype html><html><head><meta name="viewport" content="width=device-width, '
            'initial-scale=1.0"></head><body><p>BTC</p>'
            '<script>document.title = window.ARTIFACT_DATA.source;</script></body></html>')
    source = "https://api.coingecko.com/api/v3/simple/price?ids=bitcoin"
    html = observed_data.bind(page, {"source": source, "fetched_at": "2026-12-07T10:00:00+00:00"})
    assert not any("A data service" in e for e in verifiers.verify_frontend(html, is_fullstack=False).errors)


@pytest.mark.parametrize(("open_tag", "flagged"), [
    ('<script type="application/json">', False),
    ('<script type="application/ld+json">', False),
    ("<script type='text/plain'>", False),
    ('<script type="module">', True),
    ('<script type="text/javascript; charset=utf-8">', True),
    ('<script type="text/babel">', True),
    ('<script data-type="application/json">', True),
    ('<script class="type=application/json">', True),
    ('<script data-note="x type=application/json">', True),
    ('<script type="importmap">', False),
    ('<script type="text/jsx">', True),
    ('<script type="text/jscript">', True),
    ('<script type="application/x-javascript">', True),
    ('<script data-cowork-observed type="application/json">', False),
    ('<script data-cowork-observed>', False),
])
def test_only_scripts_the_browser_runs_are_read(open_tag, flagged):
    html = f'{open_tag}const u = "https://api.coingecko.com/api/v3/simple/price";</script>'
    assert (data_service_in_page(html) is not None) is flagged


@pytest.mark.parametrize("fullstack_offered", [True, False])
def test_gathering_always_keeps_a_starting_snapshot_for_live_data(tmp_path, fullstack_offered):
    """ENG-5126: a live BTC deck opened on blank numbers: nothing fetched them."""
    from anton.core.artifacts.live_data_guidance import LIVE_DATA_GATHER

    session = AsyncMock(question_count=0, _fullstack_offered=fullstack_offered)
    state = GenState(session=session, artifact_type="html-app", artifact_path=tmp_path, slug="btc",
                     user_request="A live BTC price deck")
    assert LIVE_DATA_GATHER in state.pipeline_system
    assert "fetch the current values once now" in LIVE_DATA_GATHER and "fetched_at" in LIVE_DATA_GATHER
    source = (Path(prompts.__file__).parent / "fast_static.py").read_text()
    assert "LIVE_DATA_GATHER" in source.split("Structured data handoff", 1)[1][:1200]


def test_a_deck_never_polls_and_labels_its_numbers():
    from anton.core.artifacts.presentation_guidance import CRAFT_GUIDANCE, PRESENTATION_GUIDANCE

    assert "never polls or calls a data service" in PRESENTATION_GUIDANCE
    assert '"always on"' in PRESENTATION_GUIDANCE
    assert "eyebrow" in CRAFT_GUIDANCE and "Sentence case" in CRAFT_GUIDANCE


def test_gathering_settles_the_type_itself_and_asks_only_in_plain_words(tmp_path):
    """"build me a test live full stack artifact" registered as an html-app made
    gathering ask the user "html-app or full-stack?", a choice they can't read."""
    session = AsyncMock(question_count=0, _fullstack_offered=True)
    state = GenState(session=session, artifact_type="html-app", artifact_path=tmp_path, slug="t",
                     user_request="build me a test live full stack artifact")
    system = state.pipeline_system
    assert "The artifact type is yours to settle from the request" in system
    assert "never ask the user to choose a type or any other technical option" in system
    assert "Ask only what only the user can decide, in plain words." in system
