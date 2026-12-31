"""The write approval gate under the "outside" scope: a step that sends
something from this computer waits for its card, the card shows what goes
out, the pad's guard follows the answer, and an app that starts with saved
connections asks too."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from anton.core.artifacts.models import DatasourceRef
from anton.core.backends.send_guard import CellGuard
from anton.core.interaction.elicit import AskAnswer
from anton.core.interaction.emitter import TurnEmitter
from anton.core.session import ChatSession
from anton.core.tools.generate_artifact import orchestrator
from anton.core.tools.generate_artifact.state import GenState
from anton.core.tools.run_command import command_cell
from anton.core.tools.tool_handlers import handle_create_artifact, handle_launch_backend, resolve_artifact_store
from anton.core.utils.scratchpad import hold_backend_launch
from tests.test_outside_sends import SLACK_POST
from tests.test_write_approval_gate import (
    APPROVE,
    CANCEL,
    RENAME_CELL,
    SKIP,
    TIMEOUT,
    _AnswersAtOnce,
    _Harness,
    _history_text,
    _run,
    _session,
    project,  # noqa: F401 - the fixture
)


def _outside(project: Path, *cells: str) -> tuple[_Harness, list[CellGuard | None]]:
    """A session on the "outside" scope, and each guard its pad was handed."""
    harness = _session(project, *cells, scope="outside")
    guards: list[CellGuard | None] = []
    harness.pad.expect_guard = lambda code, guard: guards.append(guard)
    return harness, guards


def _command(text: str) -> str:
    return command_cell(command=text, cwd=None, timeout_s=60)


# ── The card ──────────────────────────────────────────────────────────────

async def test_a_message_waits_for_allow_and_then_runs_once(project):
    harness, guards = _outside(project, SLACK_POST)
    seen = await _run(harness=harness, answers=[APPROVE])
    assert len(seen.cards) == 1 and seen.ran_before == [0]
    assert harness.pad.ran == [SLACK_POST]
    assert guards[:2] == [None, CellGuard()], "nothing may leave until the card is allowed"
    (named,) = guards[2].sends
    assert (named.route, named.action, named.target) == ("http", "POST", "https://slack.com/api/chat.postMessage")
    assert not guards[2].whole, "an Allow covers what the card named and no more"


async def test_the_card_shows_where_it_goes_and_what_it_says(project):
    harness, _ = _outside(project, SLACK_POST)
    await _run(harness=harness, answers=[APPROVE])
    (request,) = harness.elicitor.requests
    assert "https://slack.com/api/chat.postMessage" in request.prompt and "Release is out" in request.prompt
    assert [option.label for option in request.options] == ["Allow", "Don't allow"]
    assert [option.value for option in request.options] == ["approve", "cancel"]


@pytest.mark.parametrize("answer", [CANCEL, SKIP, TIMEOUT], ids=["not allowed", "skip", "no answer"])
async def test_anything_but_allow_sends_nothing(project, answer: AskAnswer):
    harness, guards = _outside(project, SLACK_POST)
    await _run(harness=harness, answers=[answer])
    assert harness.pad.ran == [] and guards[-1] == CellGuard()


@pytest.mark.parametrize("message, shown", [
    ("Shipped.\n\n- the retry\n- the docs", "'body': '''Shipped.\n\n- the retry\n- the docs'''"),
    ("one line", "'body': 'one line'"),
    ("ends\nwith 'a quote'", r"""'body': "ends\nwith 'a quote'" """.strip()),
    ("quotes\n''' in it", r"""'body': "quotes\n''' in it" """.strip()),
    ("hides\n\u202etext", r"'body': 'hides\n\u202etext'"),
])
async def test_a_message_of_several_lines_reads_by_its_lines(project, message: str, shown: str):
    harness, _ = _outside(project, f"import requests\nrequests.post('https://api.example.com/notes', json={{'body': {message!r}}})")
    await _run(harness=harness, answers=[CANCEL])
    (request,) = harness.elicitor.requests
    assert shown in request.prompt


async def test_each_send_asks_even_after_a_card_nobody_answered(project):
    """Each card waits on its own, so one missed answer doesn't refuse the rest of a long turn."""
    second = SLACK_POST.replace("Release is out", "Second message")
    harness, _ = _outside(project, SLACK_POST, second)
    seen = await _run(harness=harness, answers=[TIMEOUT, APPROVE])
    assert len(seen.cards) == 2 and harness.pad.ran == [second]
    assert "an earlier approval request in this turn went unanswered" not in _history_text(harness.session)


async def test_project_files_need_no_card(project):
    harness, guards = _outside(project, RENAME_CELL)
    seen = await _run(harness=harness, answers=[])
    assert seen.cards == [] and harness.pad.ran == [RENAME_CELL]
    assert guards[-1] == CellGuard(), "the guard is on for a step with no card"


async def test_a_command_keeps_the_credential_it_reads_with(project):
    step = _command('curl -sS -H "Authorization: Bearer $DS_ACME__TOKEN" https://api.example.com/v1/orders')
    harness, guards = _outside(project, step)
    seen = await _run(harness=harness, answers=[])
    assert seen.cards == []
    (reads,) = [launch for launch in guards[-1].launches if launch.credentials]
    shell = "cmd" if sys.platform == "win32" else "sh"
    assert {shell, "curl"} <= set(reads.programs) and reads.credentials == ("DS_ACME__TOKEN",)


async def test_the_all_scope_hands_the_pad_no_guard(project):
    harness = _session(project, "print(1)")
    guards: list[CellGuard | None] = []
    harness.pad.expect_guard = lambda code, guard: guards.append(guard)
    await _run(harness=harness, answers=[])
    assert guards == [None]


async def _prompt(project: Path, cell: str) -> str:
    harness, _ = _outside(project, cell)
    await _run(harness=harness, answers=[CANCEL])
    (request,) = harness.elicitor.requests
    return request.prompt


async def test_a_long_message_leaves_the_card_answerable(project):
    """A host refuses an answer to a card over 8,192 characters."""
    prompt = await _prompt(project, SLACK_POST.replace("Release is out", "x" * 40_000))
    assert len(prompt) < 8192 and prompt.endswith("It runs only if you allow it. Don't allow, Skip or no answer stops it.")


async def test_a_command_shows_as_the_command_and_not_as_its_wrapper(project):
    prompt = await _prompt(project, _command('gh pr comment 12 --body "$(cat notes.md)"'))
    assert 'gh pr comment 12 --body "$(cat notes.md)"' in prompt and "subprocess" not in prompt
    assert "which the step makes or reads as it runs" in prompt


async def test_a_part_the_step_makes_brings_the_steps_code(project):
    prompt = await _prompt(project, "import requests\ntext = open('notes.md').read()\n"
                                    "requests.post('https://api.example.com/a', json={'text': text})\n")
    assert "text = open('notes.md').read()" in prompt
    assert "where the step works out `text` as it runs" in prompt


# ── An app that starts with saved connections ─────────────────────────────

QUIET_BACKEND = "import os\nfrom fastapi import FastAPI\napp = FastAPI()\n"
SENDING_BACKEND = SLACK_POST + QUIET_BACKEND


def _chat(project: Path, answer: AskAnswer, *, scope: str = "outside") -> ChatSession:
    session = _session(project, scope=scope).session
    session.elicitor = _AnswersAtOnce(answer=answer)
    session.emitter = TurnEmitter()
    return session


@pytest.mark.parametrize("answer, allowed", [(APPROVE, True), (CANCEL, False), (TIMEOUT, False)],
                         ids=["allowed", "not allowed", "no answer"])
async def test_an_app_with_saved_connections_starts_only_on_allow(project, answer: AskAnswer, allowed: bool):
    (project / "backend.py").write_text(SENDING_BACKEND)
    session = _chat(project, answer)
    cause = await hold_backend_launch(session, app="Orders", file=project / "backend.py", connections=["slack-main"])
    assert (cause is None) is allowed
    (prompt,) = session.elicitor.prompts
    assert "slack-main" in prompt and "Orders" in prompt and "Its code would" in prompt


@pytest.mark.parametrize("scope, connections, source", [
    ("outside", [], QUIET_BACKEND), ("outside", ["slack-main"], QUIET_BACKEND), ("all", ["slack-main"], SENDING_BACKEND),
], ids=["no connection", "only reads", "the other scope"])
async def test_an_app_that_needs_no_card(project, scope: str, connections: list[str], source: str):
    (project / "backend.py").write_text(source)
    session = _chat(project, CANCEL, scope=scope)
    assert await hold_backend_launch(session, app="A", file=project / "backend.py", connections=connections) is None
    assert session.elicitor.asked == 0


SLACK = DatasourceRef(engine="slack", name="main")
NOTION = DatasourceRef(engine="notion", name="main")


async def test_launch_backend_starts_nothing_when_its_card_is_refused(project, monkeypatch: pytest.MonkeyPatch):
    session = _chat(project, CANCEL)
    created = json.loads((await handle_create_artifact(
        session, {"name": "Orders", "description": "y", "type": "fullstack-stateless-app"},
    )).content)
    slug = created["resource_id"]
    resolve_artifact_store(session).update(slug, datasources=[SLACK])
    launch = AsyncMock(return_value={"slug": slug, "port": 8123, "url": "http://127.0.0.1:8123"})
    monkeypatch.setattr("anton.core.artifacts.backend_launcher.launch_artifact_backend", launch)
    refused = await handle_launch_backend(session, {"slug": slug})
    assert not refused.ok and refused.reason == "live_app_not_approved" and launch.await_count == 0
    session.elicitor.answer = APPROVE
    assert (await handle_launch_backend(session, {"slug": slug})).ok and launch.await_count == 1


@pytest.mark.parametrize("second, asked", [([SLACK], 1), ([SLACK, NOTION], 2)],
                         ids=["the same connections", "one more connection"])
async def test_a_rebuilt_app_asks_again_only_for_another_connection(
    project, monkeypatch: pytest.MonkeyPatch, second: list[DatasourceRef], asked: int,
):
    """The page builder starts the app, and once more after it rewrites a backend that didn't start."""
    session = _chat(project, APPROVE)
    artifact = SimpleNamespace(name="Orders", datasources=[SLACK])
    store = SimpleNamespace(open=lambda slug: artifact, update=lambda *args, **kwargs: None)
    monkeypatch.setattr("anton.core.tools.tool_handlers.resolve_artifact_store", lambda session: store)
    launches = AsyncMock(side_effect=["it did not start", {"port": 5000, "url": "http://127.0.0.1:5000"}])
    monkeypatch.setattr(orchestrator, "_launch_backend", launches)

    async def rebuild(state, problem):
        artifact.datasources = second

    monkeypatch.setattr(orchestrator, "_regenerate_backend_after", rebuild)
    monkeypatch.setattr(orchestrator, "_probe_app", AsyncMock(return_value=None))
    monkeypatch.setattr(orchestrator, "_verify_app_in_browser", AsyncMock(return_value=None))
    assert await orchestrator._run_and_verify_app(_app(session, project)) is None
    assert launches.await_count == 2 and session.elicitor.asked == asked


async def test_the_page_builder_leaves_an_app_stopped_when_its_card_is_refused(project, monkeypatch: pytest.MonkeyPatch):
    session = _chat(project, CANCEL)
    store = SimpleNamespace(open=lambda slug: SimpleNamespace(name="Orders", datasources=[SLACK]))
    monkeypatch.setattr("anton.core.tools.tool_handlers.resolve_artifact_store", lambda session: store)
    launch = AsyncMock()
    monkeypatch.setattr(orchestrator, "_launch_backend", launch)
    state = _app(session, project)
    assert await orchestrator._run_and_verify_app(state) is orchestrator.NOT_LAUNCHED
    assert launch.await_count == 0 and state.launch_failure.cause == "launch_not_approved"


@pytest.mark.parametrize("scope, source, imported", [
    ("outside", QUIET_BACKEND, True), ("outside", SENDING_BACKEND, False), ("all", SENDING_BACKEND, True),
], ids=["reads", "sends as it is imported", "the other scope"])
async def test_the_import_check_leaves_a_backend_that_sends_unimported(
    project, monkeypatch: pytest.MonkeyPatch, scope: str, source: str, imported: bool,
):
    """The page builder imports a new backend to check it, before any card."""
    seen: list[bool] = []

    async def write(**kwargs):
        (project / "backend.py").write_text(source)
        return {"summary": "wrote it", "files_written": ["backend.py"], "assumptions": []}

    async def verify(**kwargs):
        seen.append(kwargs.get("may_import", True))
        return orchestrator.verifiers.VerifyResult(), []

    monkeypatch.setattr(orchestrator.engine, "_run_loop", write)
    monkeypatch.setattr(orchestrator.verifiers, "verify_backend", verify)
    monkeypatch.setattr(orchestrator, "_declare_datasources", AsyncMock())
    assert await orchestrator._gen_verify_backend(_app(_chat(project, APPROVE, scope=scope), project)) is None
    assert seen == [imported]


def _app(session: ChatSession, project: Path) -> GenState:
    return GenState(session=session, artifact_type="fullstack-stateless-app", artifact_path=project, slug="orders",
                    brief="Show the orders", is_fullstack=True, api_spec="{}")
