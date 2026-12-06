"""A request for live data gets a backend that polls, or an honest snapshot (ENG-5126).

A page in the preview and once published reaches no host but jsDelivr, so a
"real-time stock dashboard" that fetched prices from the browser showed
nothing in either place.
"""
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
)
from anton.core.llm.prompt_builder import ChatSystemPromptBuilder, SystemPromptContext
from anton.core.tools.generate_artifact import prompts, verifiers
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
    assert ("runs once it is published" in system) is (fullstack_offered and not reachable)


def test_with_a_backend_live_data_goes_to_a_polling_fullstack_app_and_never_fakes():
    assert '`type="fullstack-stateless-app"`' in LIVE_DATA_AGENT
    assert "its preview shows the page with the values you passed" in LIVE_DATA_AGENT_PUBLISHED
    for text in (LIVE_DATA_AGENT, LIVE_DATA_AGENT_STATIC):
        assert "never fake updates" in text
        assert "time you fetched it" in text
    assert "runs no app backends" in LIVE_DATA_AGENT_STATIC
    assert "fullstack" not in LIVE_DATA_AGENT_STATIC


def test_every_page_writer_forbids_browser_data_calls_and_labels_snapshots(tmp_path):
    html = prompts.build_subagent_system_prompt(tmp_path)
    frontend = prompts.build_frontend_system_prompt(tmp_path)
    for system in (html, frontend):
        assert system.count(LIVE_DATA_PAGE) == 1
    # Only a fullstack frontend has a backend to poll.
    assert LIVE_DATA_POLLING in frontend
    assert LIVE_DATA_POLLING not in html
    assert "Data as of" in LIVE_DATA_PAGE
    assert "through a URL held in a\n  variable" in LIVE_DATA_PAGE
    assert "setTimeout" in LIVE_DATA_POLLING and "hidden" in LIVE_DATA_POLLING


def test_a_live_fullstack_page_starts_from_the_snapshot_it_was_given(tmp_path):
    """So it shows numbers in a preview before the app is published (ENG-5126)."""
    assert "pass them as `known_data`" in LIVE_DATA_AGENT
    frontend = " ".join(prompts.build_frontend_system_prompt(tmp_path).split())
    assert "except the snapshot of a live view" in frontend
    assert "a preview that has no backend" in frontend
    assert "except the snapshot of a live view" not in prompts.build_subagent_system_prompt(tmp_path)


def test_the_backend_caches_briefly_and_says_when_it_fetched(tmp_path):
    system = prompts.build_backend_system_prompt(tmp_path, stateless=True)
    assert system.count(LIVE_DATA_BACKEND) == 1
    assert "fetched_at" in LIVE_DATA_BACKEND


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
    assert "if (!isUrl && isWeb && !isLoopback && url.hostname !== 'cdn.jsdelivr.net')" in runner
    assert "result.blockedRequests.push" in runner
    # Websockets to another host are blocked too; data: and blob: never are.
    assert "['http:', 'https:', 'ws:', 'wss:'].includes(url.protocol)" in runner


@pytest.mark.parametrize("builder", [prompts.build_subagent_system_prompt, prompts.build_frontend_system_prompt])
def test_each_rule_starts_on_its_own_line(builder, tmp_path):
    """GEOGRAPHY_GUIDANCE ends without a newline; the next item was glued to it."""
    system = builder(tmp_path)
    assert "\n- LIVE DATA:" in system
    assert ".- LIVE DATA" not in system and ".- CRAFT" not in system


def test_the_html_app_prompt_still_says_nothing_of_servers(tmp_path):
    system = prompts.build_subagent_system_prompt(tmp_path).lower()
    assert "fullstack" not in system and "backend" not in system and "api(" not in system
