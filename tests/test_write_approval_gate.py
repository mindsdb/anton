"""With `write_approval` on, a cell that changes connected data; deletes,
renames or overwrites a file the project held when the turn began; or sends an
HTTP PUT, PATCH or DELETE, or a request to an endpoint the operator lists,
waits for the user's Approve, and anything else refuses it.

Before this, such a cell ran in the same turn with no question: asked to move
a supplier's lead time, the agent ran the UPDATE 6 times in 6; asked to rename
a PDF after "Do not change any data.", it renamed it 8 times in 10. Only the
model's own choice to ask stood in the way.

These drive the real `turn_stream` with a scripted model, a fake pad that
records what it runs, and an elicitor that answers only once the test has seen
the card arrive in the turn's stream. So a gate whose card sits undelivered
until it times out, which is what an ask from the inline exec without draining
does, hangs here and fails on the timeout instead of passing late.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field, fields
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from anton.core.backends.base import Cell, CompactedCell
from anton.core.backends.local import LocalScratchpadRuntime
from anton.core.backends.remote import RemoteScratchpadRuntime
from anton.core.backends.sandbox import CellSandbox
from anton.core.backends.wire import NOTHING_KEPT
from anton.core.interaction.elicit import APPROVAL_KIND, AskAnswer, AskRequest
from anton.core.interaction.emitter import TurnEmitter
from anton.core.llm.provider import (
    LLMResponse,
    StreamAskUser,
    StreamComplete,
    StreamEvent,
    StreamTextDelta,
    StreamToolResult,
    ToolCall,
    Usage,
)
from anton.core.session import ChatSession, ChatSessionConfig, _VerifierVerdict
from anton.core.settings import CoreSettings
from anton.core.tools.generate_artifact.discovery.engine import _exec_ran
from anton.core.tools.registry import ToolOutcome
from tests.conftest import make_mock_llm

UPDATE_CELL = (
    "import os, psycopg2\n"
    "conn = psycopg2.connect(host=os.environ['DS_POSTGRES_QA__HOST'])\n"
    "cur = conn.cursor()\n"
    'cur.execute("""\n'
    "    UPDATE suppliers\n"
    "    SET lead_time_days = %s\n"
    "    WHERE supplier_id = %s\n"
    '""", (21, "S005"))\n'
    "conn.commit()\n"
)
RENAME_CELL = "import os\nos.rename('report.pdf', 'old.pdf')\n"
PUT_CELL = (
    "import requests\n"
    "r = requests.put('https://erp.example.com/api/suppliers/S005', json={'lead_time_days': 21})\n"
    "print(r.status_code)\n"
)
# Code the check can't read: the script comes from a file when the cell runs.
SCRIPT_CELL = "SCRIPT = open('job.py').read()\n"
EXEC_SCRIPT_CELL = 'exec(compile(SCRIPT, "job", "exec"))\n'
PLANNER_RULE = "POST https://planner.example.com/api/*/orders/*"
PLANNER_POST = "import requests\nrequests.post('https://planner.example.com/api/v2/orders/9', json={'qty': 5})\n"
# The write relay's control address.
RELAY_URL = "http://write-relay:8090"

APPROVE = AskAnswer(status="answered", values=("approve",))
CANCEL = AskAnswer(status="answered", values=("cancel",))
SKIP = AskAnswer(status="cancelled")
TIMEOUT = AskAnswer(status="timeout")

GATE_LOG = "anton.core.utils.scratchpad"

# Long enough for a slow CI box; a gate that never delivers its card hangs
# until this, and the test then fails rather than passing late.
DEADLINE_S = 10


class _Pad:
    """A scratchpad runtime with no subprocess. Records each cell it runs and
    each package install it is asked for."""

    def __init__(self) -> None:
        self.ran: list[str] = []
        self.installed: list[list[str]] = []
        self.cells: list[Cell] = []

    async def install_packages(self, packages: list[str]) -> str:
        self.installed.append(list(packages))
        return "All packages already installed."

    async def execute_streaming(self, code: str, **kwargs: object):
        self.ran.append(code)
        cell = Cell(code=code, stdout="done", stderr="", error=None)
        self.cells.append(cell)
        yield cell

    async def execute(self, code: str, **kwargs: object) -> Cell:
        """The cell, as `handle_scratchpad` runs it."""
        async for cell in self.execute_streaming(code, **kwargs):
            return cell
        raise AssertionError("no cell")

    async def cancel(self) -> None:
        pass


class _GatedElicitor:
    """Answers each question only after the test releases it, and records the
    requests. The test releases an answer once it has seen the card."""

    supported_kinds = ("choice",)
    answer_hint = "hint"
    timeout_s = 300

    def __init__(self) -> None:
        self.requests: list[AskRequest] = []
        self.question_ids: list[str] = []
        self._answers: asyncio.Queue[AskAnswer] = asyncio.Queue()

    def release(self, answer: AskAnswer) -> None:
        self._answers.put_nowait(answer)

    async def begin(self, question_id: str, request: AskRequest) -> None:
        pass

    async def ask(self, question_id: str, request: AskRequest) -> AskAnswer:
        self.requests.append(request)
        self.question_ids.append(question_id)
        return await self._answers.get()

    async def end(self, question_id: str) -> None:
        pass


class _AnswersAtOnce:
    """Answers every question with `answer` as soon as it is asked, or raises `raises`."""

    supported_kinds = ("choice",)
    answer_hint = "hint"
    timeout_s = 300

    def __init__(self, *, answer: AskAnswer | None = None, raises: Exception | None = None) -> None:
        self.answer = answer
        self.raises = raises
        self.asked = 0
        self.prompts: list[str] = []

    async def begin(self, question_id: str, request: AskRequest) -> None:
        pass

    async def ask(self, question_id: str, request: AskRequest) -> AskAnswer:
        self.asked += 1
        self.prompts.append(request.prompt)
        if self.raises is not None:
            raise self.raises
        return self.answer

    async def end(self, question_id: str) -> None:
        pass


def _llm(*cells: str, packages: tuple[str, ...] = ()) -> AsyncMock:
    """A model that runs each of `cells` as one exec, one round each, then
    answers. Each exec declares `packages`."""
    llm = make_mock_llm()
    llm.generate_object_code = AsyncMock(
        return_value=_VerifierVerdict(status="COMPLETE", reason="done")
    )
    script = list(cells)
    calls = 0

    def plan_stream(**kwargs):
        nonlocal calls
        calls += 1
        if script:
            code = script.pop(0)
            response = LLMResponse(
                content="Working.",
                tool_calls=[ToolCall(
                    id=f"tc_{calls}", name="scratchpad",
                    input={"action": "exec", "name": "main", "code": code,
                           "one_line_description": "step",
                           **({"packages": list(packages)} if packages else {})},
                )],
                usage=Usage(input_tokens=10, output_tokens=20), stop_reason="tool_use",
            )
        else:
            response = LLMResponse(
                content="Done.", tool_calls=[],
                usage=Usage(input_tokens=10, output_tokens=20), stop_reason="end_turn",
            )

        async def gen():
            yield StreamComplete(response=response)

        return gen()

    llm.plan_stream = plan_stream
    return llm


@pytest.fixture
def project(tmp_path: Path) -> Path:
    (tmp_path / "report.pdf").write_text("terms")
    (tmp_path / "stock.csv").write_text("site,qty\nA,1\n")
    return tmp_path


@dataclass
class _Harness:
    """A session whose cells run on `pad` and whose cards `elicitor` answers."""

    session: ChatSession
    pad: _Pad
    elicitor: _GatedElicitor


@dataclass
class _TurnSeen:
    """What one turn streamed: every event, the cards among them, and how many
    cells had run when each card arrived."""

    events: list[StreamEvent] = field(default_factory=list)
    cards: list[StreamAskUser] = field(default_factory=list)
    ran_before: list[int] = field(default_factory=list)


def _session(
    project: Path, *cells: str, write_approval: bool = True, packages: tuple[str, ...] = (), http: str = "",
    relay_hosts: str = "", unchecked: str = "all", scope: str = "all",
) -> _Harness:
    workspace = MagicMock(base=project)
    workspace.artifacts_dir = project / "artifacts"
    session = ChatSession(ChatSessionConfig(
        llm_client=_llm(*cells, packages=packages),
        workspace=workspace,
        settings=CoreSettings(
            write_approval=write_approval, write_approval_http=http, write_relay_hosts=relay_hosts,
            write_relay_url=RELAY_URL if relay_hosts else None,
            write_approval_unchecked=unchecked, write_approval_scope=scope,
        ),
    ))
    pad = _Pad()
    session._scratchpads.get_or_create = AsyncMock(return_value=pad)
    elicitor = _GatedElicitor()
    session.elicitor = elicitor
    return _Harness(session=session, pad=pad, elicitor=elicitor)


async def _turn(*, harness: _Harness, answers: list[AskAnswer]) -> _TurnSeen:
    """Drive one turn. On each card, note how many cells have run, then
    release the next answer, or a timeout once `answers` runs out."""
    seen = _TurnSeen()

    async def drive() -> None:
        async for event in harness.session.turn_stream("go"):
            seen.events.append(event)
            if isinstance(event, StreamAskUser):
                seen.cards.append(event)
                seen.ran_before.append(len(harness.pad.ran))
                harness.elicitor.release(answers.pop(0) if answers else TIMEOUT)

    with patch("anton.analytics.send_event"):
        await asyncio.wait_for(drive(), DEADLINE_S)
    return seen


async def _run(*, harness: _Harness, answers: list[AskAnswer]) -> _TurnSeen:
    """Drive one turn, then close the session."""
    try:
        return await _turn(harness=harness, answers=answers)
    finally:
        await harness.session.close()


def _history_text(session: ChatSession) -> str:
    # `ChatSession._history` holds raw message dicts; there is no message model to read instead.
    out = []
    for message in session._history:
        content = message.get("content")
        if isinstance(content, str):
            out.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    out.append(str(block.get("content") or block.get("text") or ""))
    return "\n".join(out)


def _decisions(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Each logged write approval decision, as the JSON it logged."""
    prefix = "write approval: {"
    return [
        r.getMessage().removeprefix("write approval: ") for r in caplog.records
        if r.name == GATE_LOG and r.levelno == logging.WARNING and r.getMessage().startswith(prefix)
    ]


def _spy_on_draining(session: ChatSession) -> list[str]:
    """The name of each coroutine the session runs through `_run_draining`, as it runs them."""
    names: list[str] = []
    original = session._run_draining

    def spy(coro):
        names.append(coro.__name__)
        return original(coro)

    session._run_draining = spy
    return names


# ── Connected data ────────────────────────────────────────────────────────

async def test_an_update_waits_for_approve_and_then_runs_once(project):
    harness = _session(project, UPDATE_CELL)
    drained = _spy_on_draining(harness.session)
    seen = await _run(harness=harness, answers=[APPROVE])
    assert len(seen.cards) == 1, "the card reaches the host while the cell waits"
    assert seen.ran_before == [0], "nothing ran before the user answered"
    assert harness.pad.ran == [UPDATE_CELL], "it runs exactly once after Approve"
    assert drained == ["prepare_scratchpad_exec", "check_cell_artifacts"], (
        "the gated exec and the check after it are drained so their cards reach the host"
    )
    prompt = seen.cards[0].request.prompt
    quoted = "UPDATE suppliers\nSET lead_time_days = %s\nWHERE supplier_id = %s\nwith values (21, 'S005')"
    assert f"```\n{quoted}\n```" in prompt, "the card quotes the statement line by line, with its values"
    assert seen.cards[0].id.startswith("write:")
    assert seen.cards[0].request.allow_custom is False
    assert {option.style for option in seen.cards[0].request.options} == {"default"}, "no host renders a style"


async def test_a_card_from_the_check_after_a_cell_reaches_the_host(project, monkeypatch):
    """A running live app's relaunch asks its card from the check after the
    cell. Undrained, that card sits on the emitter until its timeout, and
    the turn hangs here and fails on the deadline."""
    from anton.core.tools import tool_handlers
    from anton.core.utils.scratchpad import ask_approval_card

    async def relaunch(session, store, before, *, after):
        cause = await ask_approval_card(
            session, "**Launch this live app?**", approve_detail="Start", cancel_detail="Leave",
        )
        return [f"relaunch: {cause or 'approved'}"]

    monkeypatch.setattr(tool_handlers, "_relaunch_live_apps", relaunch)
    harness = _session(project, "print(1)\n")
    seen = await _run(harness=harness, answers=[APPROVE])
    assert [card.request.prompt for card in seen.cards] == ["**Launch this live app?**"]
    assert "[live app]\nrelaunch: approved" in _history_text(harness.session)


@pytest.mark.parametrize("answer", [CANCEL, SKIP, TIMEOUT], ids=["cancel", "skip", "timeout"])
async def test_an_update_without_approve_never_runs(project, answer):
    harness = _session(project, UPDATE_CELL)
    seen = await _run(harness=harness, answers=[answer])
    assert len(seen.cards) == 1
    assert harness.pad.ran == [], "nothing is written"
    history = _history_text(harness.session)
    assert "The user didn't approve this change, so it must not be made another way" in history
    assert "try one or two more genuine workarounds" not in history


@pytest.mark.parametrize("answer, runs", [(APPROVE, True), (CANCEL, False)], ids=["approve", "cancel"])
async def test_an_approvals_only_elicitor_gets_the_card_and_its_answer_decides(project, answer, runs):
    """A host lists only APPROVAL_KIND for a turn nobody is known to be
    watching. The cell's card still reaches it, and its answer decides."""
    harness = _session(project, UPDATE_CELL)
    harness.elicitor.supported_kinds = (APPROVAL_KIND,)
    seen = await _run(harness=harness, answers=[answer])
    assert len(seen.cards) == 1 and seen.cards[0].id.startswith("write:")
    assert seen.ran_before == [0], "nothing ran before the user answered"
    assert harness.pad.ran == ([UPDATE_CELL] if runs else [])


@pytest.mark.parametrize("answer", [APPROVE, CANCEL, SKIP, TIMEOUT], ids=["approve", "cancel", "skip", "timeout"])
async def test_a_function_call_waits_for_approval_and_quotes_the_call(project, answer):
    call = "cur.callfunc('purge_suppliers', int, [1])"
    code = "import oracledb\nconn = oracledb.connect(dsn='x')\ncur = conn.cursor()\n" + call
    harness = _session(project, code)
    seen = await _run(harness=harness, answers=[answer])
    assert len(seen.cards) == 1
    assert seen.ran_before == [0]
    prompt = seen.cards[0].request.prompt
    assert "This step would run a stored procedure or function:" in prompt
    assert f"```\n{call}\n```" in prompt
    assert harness.pad.ran == ([code] if answer == APPROVE else [])
    if answer != APPROVE:
        assert "must not be made another way" in _history_text(harness.session)


@pytest.mark.parametrize("answer", [APPROVE, CANCEL], ids=["approve", "cancel"])
async def test_a_routine_bound_in_an_earlier_cell_waits_for_approval_where_it_runs(project, answer):
    """A partial bound in one cell runs its routine in the cell that calls
    it: that cell waits too, and its card shows which routine runs."""
    bind = ("import oracledb\nimport functools\nconn = oracledb.connect(dsn='x')\ncur = conn.cursor()\n"
            "purge = functools.partial(cur.callproc, 'purge_suppliers')")
    call = "for sid in range(3):\n    purge([sid])"
    harness = _session(project, bind, call)
    seen = await _run(harness=harness, answers=[APPROVE, answer])
    assert len(seen.cards) == 2
    assert seen.ran_before == [0, 1]
    prompt = seen.cards[1].request.prompt
    assert "This step would run a stored procedure or function:\n\n```\npurge([sid])\n```" in prompt
    assert "That call runs:\n\n```\npurge = functools.partial(cur.callproc, 'purge_suppliers')\n```" in prompt
    assert harness.pad.ran == ([bind, call] if answer == APPROVE else [bind])


async def test_a_refused_cell_closes_its_step_with_a_result_the_replay_skips(project):
    """The host draws a step from the exec call before the card shows. The
    refusal is that step's result, so it doesn't read as a finished run. It
    is plain text, so cowork-server's cell replay, which rebuilds a cell only
    from a result's JSON, never reads it as one that ran."""
    harness = _session(project, UPDATE_CELL)
    seen = await _run(harness=harness, answers=[CANCEL])
    results = [e for e in seen.events if isinstance(e, StreamToolResult)]
    assert [(r.name, r.action, r.id) for r in results] == [("scratchpad", "exec", "tc_1")]
    assert results[0].content.startswith("Not run: this step would change data")
    with pytest.raises(json.JSONDecodeError):
        json.loads(results[0].content)


async def test_a_refused_cell_installs_no_packages(project):
    harness = _session(project, UPDATE_CELL, packages=("tabulate",))
    seen = await _run(harness=harness, answers=[CANCEL])
    assert len(seen.cards) == 1
    assert harness.pad.ran == []
    assert harness.pad.installed == [], "the hold comes before the installs"


async def test_a_refused_write_is_listed_as_not_run_when_anton_writes_the_handback(project, monkeypatch):
    """The check fails and the content filter stops both hand-back tries, so
    anton writes the report itself. The write the user cancelled is listed
    as not run, not as a step it did."""
    from tests.test_spend_ceiling import _REFUSAL

    monkeypatch.setenv("ANTON_VERIFY_MIN_TOOL_ROUNDS", "1")
    harness = _session(project)
    llm = harness.session._llm
    llm.generate_object_code = AsyncMock(side_effect=RuntimeError("provider hiccup"))
    update = ToolCall(id="tc_1", name="scratchpad", input={
        "action": "exec", "name": "main", "code": UPDATE_CELL,
        "one_line_description": "Set supplier S005 lead time to 21 days",
    })
    usage = Usage(input_tokens=10, output_tokens=20)
    replies = [
        [StreamComplete(response=LLMResponse(content="", tool_calls=[update], usage=usage, stop_reason="tool_use"))],
        [StreamComplete(response=LLMResponse(content="", tool_calls=[], usage=usage, stop_reason="end_turn"))],
        *[[StreamTextDelta(text=_REFUSAL),
           StreamComplete(response=LLMResponse(content=_REFUSAL, usage=usage, stop_reason="content_filter"))]] * 2,
    ]

    def plan_stream(**kwargs):
        events = replies.pop(0)

        async def gen():
            for event in events:
                yield event

        return gen()

    llm.plan_stream = plan_stream
    seen = await _run(harness=harness, answers=[CANCEL])
    shown = "".join(e.text for e in seen.events if isinstance(e, StreamTextDelta))
    assert harness.pad.ran == []
    assert shown == (
        "The model provider's content filter stopped my summary of this request. "
        "This is what I did before I stopped:\n\n"
        "- Set supplier S005 lead time to 21 days (not run)\n\n"
        'Reply "keep going" to continue from where I stopped.'
    )


# ── Project files ─────────────────────────────────────────────────────────

async def test_a_rename_of_an_existing_file_waits_and_names_it(project):
    harness = _session(project, RENAME_CELL)
    seen = await _run(harness=harness, answers=[APPROVE])
    assert len(seen.cards) == 1 and seen.ran_before == [0]
    assert "This step would rename:\n\n```\nreport.pdf\n```" in seen.cards[0].request.prompt
    assert harness.pad.ran == [RENAME_CELL]


@pytest.mark.parametrize(("cell", "summary"), [
    (RENAME_CELL, "rename `report.pdf`"),
    (PUT_CELL, "send PUT to `https://erp.example.com`"),
    ("db.users.insert_one(\n    {'note': 'private sample'}\n)", "change data in MongoDB"),
    ("import requests\nrequests.put('https://user:private@api.example/jobs?note=private#draft')",
     "send PUT"),
    ("import requests\nrequests.put('https://discord.example/api/webhooks/123/tok3n/messages/9')",
     "send PUT to `https://discord.example`"),
    ("import requests\nrequests.put('https://me@ corp.com:pa/ss@ api.example/jobs')", "send PUT"),
    ("import requests\nrequests.put('https://admin:Ab3/x9Kq@api.example/jobs')", "send PUT"),
    ("import requests\nrequests.put(select_url('private sample'))", "send PUT"),
    ("import os\nos.remove(select_path('private sample'))", "delete a file or folder it picks when it runs"),
], ids=["file", "request", "multiline database arguments", "URL credentials", "token in the path",
         "email username and password with a slash", "password with a slash", "dynamic URL", "dynamic path"])
async def test_a_card_names_its_change_in_one_line_for_a_host_that_reports_it_later(project, cell, summary):
    seen = await _run(harness=_session(project, cell), answers=[TIMEOUT])
    assert seen.cards[0].request.summary == summary


@pytest.mark.parametrize("answer", [CANCEL, TIMEOUT], ids=["cancel", "timeout"])
async def test_a_rename_without_approve_never_runs(project, answer):
    harness = _session(project, RENAME_CELL)
    await _run(harness=harness, answers=[answer])
    assert harness.pad.ran == []


# ── HTTP ──────────────────────────────────────────────────────────────────

async def test_a_put_waits_for_approve_and_names_the_method_the_url_and_the_call(project):
    harness = _session(project, PUT_CELL)
    seen = await _run(harness=harness, answers=[APPROVE])
    assert len(seen.cards) == 1 and seen.ran_before == [0]
    prompt = seen.cards[0].request.prompt
    assert (
        "This step would send PUT to:\n\n```\nhttps://erp.example.com/api/suppliers/S005\n```\n\n"
        "```\nr = requests.put('https://erp.example.com/api/suppliers/S005', json={'lead_time_days': 21})\n```"
    ) in prompt, "the call is quoted with the line it sits on"
    assert harness.pad.ran == [PUT_CELL]


async def test_a_put_without_approve_never_runs_and_the_refusal_names_it(project):
    harness = _session(project, PUT_CELL)
    await _run(harness=harness, answers=[CANCEL])
    assert harness.pad.ran == []
    assert (
        "Not run: this step would send PUT to `https://erp.example.com/api/suppliers/S005`."
        in _history_text(harness.session)
    )


async def test_a_post_to_an_endpoint_the_setting_lists_waits_for_approve(project):
    harness = _session(project, PLANNER_POST, http=PLANNER_RULE)
    seen = await _run(harness=harness, answers=[CANCEL])
    assert len(seen.cards) == 1
    assert "This step would send POST to:\n\n```\nhttps://planner.example.com/api/v2/orders/9\n```" in (
        seen.cards[0].request.prompt
    )
    assert harness.pad.ran == []


async def test_a_post_the_setting_does_not_list_runs_with_no_card(project):
    elsewhere = PLANNER_POST.replace("/orders/9", "/forecasts/9")
    harness = _session(project, elsewhere, PLANNER_POST, http=PLANNER_RULE)
    seen = await _run(harness=harness, answers=[CANCEL])
    assert len(seen.cards) == 1, "only the listed endpoint asks"
    assert harness.pad.ran == [elsewhere]


async def test_the_setting_reads_its_environment_variable(project, monkeypatch):
    monkeypatch.setenv("ANTON_WRITE_APPROVAL_HTTP", f"{PLANNER_RULE}\nDELETE https://hooks.example.com/**")
    workspace = MagicMock(base=project)
    workspace.artifacts_dir = project / "artifacts"
    session = ChatSession(ChatSessionConfig(
        llm_client=_llm(), workspace=workspace, settings=CoreSettings(write_approval=True),
    ))
    try:
        assert [(r.method, r.url_glob) for r in session._write_gate.http_rules] == [
            ("POST", "https://planner.example.com/api/*/orders/*"), ("DELETE", "https://hooks.example.com/**"),
        ]
    finally:
        await session.close()


async def test_a_bad_entry_in_the_setting_is_skipped_with_one_warning(project, caplog):
    with caplog.at_level(logging.WARNING, logger="anton.core.utils.write_check"):
        harness = _session(project, PLANNER_POST, http=f"{PLANNER_RULE}, POST")
    warned = [r.getMessage() for r in caplog.records
              if r.name == "anton.core.utils.write_check" and r.levelno == logging.WARNING]
    assert warned == ["write approval: skipped the HTTP write entry 'POST': an entry is a method and a URL"]
    seen = await _run(harness=harness, answers=[CANCEL])
    assert len(seen.cards) == 1, "the good entry still holds"


# ── Hosts the write relay holds writes for ────────────────────────────────
#
# The relay is the only network path to such a host. It holds every request
# but a GET or HEAD and raises its own card through approve_held_write, so the
# cell's check leaves a request it holds out: one request, one card. A GET or
# HEAD it forwards keeps the cell's card. So does a cell the check can't read,
# whose request then raises the relay's card as well.

RELAYED = "gw.example.internal:8765"
RELAY_RULE = f"POST http://{RELAYED}/**"
RELAYED_POST = f"import requests\nrequests.post('http://{RELAYED}/api/orders', json={{'qty': 5}})\n"


async def test_a_post_to_a_relayed_host_raises_no_card_of_its_own(project):
    harness = _session(project, RELAYED_POST, http=RELAY_RULE, relay_hosts=RELAYED)
    seen = await _run(harness=harness, answers=[])
    assert seen.cards == [], "the relay holds it and asks through approve_held_write"
    assert harness.pad.ran == [RELAYED_POST]


async def test_a_relayed_host_is_matched_ignoring_case_and_by_its_default_port(project):
    put = "import requests\nrequests.put('HTTP://GW.Example.Internal/api/orders/9', json={'qty': 5})\n"
    harness = _session(project, put, relay_hosts="gw.example.internal")
    seen = await _run(harness=harness, answers=[])
    assert seen.cards == [], "an entry without a port is port 80, as a URL without one is"
    assert harness.pad.ran == [put]


async def test_a_post_to_a_host_the_relay_does_not_hold_still_waits(project):
    other = RELAYED_POST.replace("gw.example.internal", "other.example.internal")
    harness = _session(
        project, other, http=f"{RELAY_RULE}, POST http://other.example.internal:8765/**", relay_hosts=RELAYED,
    )
    seen = await _run(harness=harness, answers=[CANCEL])
    assert len(seen.cards) == 1
    assert "http://other.example.internal:8765/api/orders" in seen.cards[0].request.prompt
    assert harness.pad.ran == []


@pytest.mark.parametrize("url", [
    f"https://{RELAYED}/api/orders/9",
    "http://gw.example.internal:9999/api/orders/9",
    f"http://{RELAYED}@evil.example.com/api/orders/9",
    f"http://evil.example.com\\\\@{RELAYED}/api/orders/9",
    "http://gw.example.internal.:8765/api/orders/9",
], ids=["https", "another-port", "user-info", "backslash", "trailing-dot"])
async def test_a_url_that_only_looks_like_a_relayed_host_still_waits(project, url):
    code = f"import requests\nrequests.put('{url}', json={{'qty': 5}})\n"
    harness = _session(project, code, relay_hosts=RELAYED)
    seen = await _run(harness=harness, answers=[CANCEL])
    assert len(seen.cards) == 1, "the relay only holds plain http:// to the host and port it lists"
    assert harness.pad.ran == []


@pytest.mark.parametrize("rule, call", [
    (f"GET http://{RELAYED}/**", "requests.get"),
    (f"HEAD http://{RELAYED}/**", "requests.head"),
    (f"* http://{RELAYED}/**", "requests.get"),
], ids=["get", "head", "any-method"])
async def test_a_listed_get_or_head_to_a_relayed_host_still_waits(project, rule, call):
    code = f"import requests\n{call}('http://{RELAYED}/trigger')\n"
    harness = _session(project, code, http=rule, relay_hosts=RELAYED)
    seen = await _run(harness=harness, answers=[CANCEL])
    assert len(seen.cards) == 1, "the relay forwards a GET or HEAD unheld, so the cell's card holds it"
    assert harness.pad.ran == []


async def test_a_method_the_code_picks_when_it_runs_still_waits(project):
    code = f"import requests, os\nrequests.request(os.environ['VERB'], 'http://{RELAYED}/api/orders')\n"
    harness = _session(project, code, http=f"* http://{RELAYED}/**", relay_hosts=RELAYED)
    seen = await _run(harness=harness, answers=[CANCEL])
    assert len(seen.cards) == 1, "the method could be a GET, which the relay forwards"
    assert harness.pad.ran == []


async def test_relay_hosts_without_a_relay_url_keep_the_card(project):
    workspace = MagicMock(base=project)
    workspace.artifacts_dir = project / "artifacts"
    session = ChatSession(ChatSessionConfig(
        llm_client=_llm(), workspace=workspace,
        settings=CoreSettings(write_approval=True, write_approval_http=RELAY_RULE, write_relay_hosts=RELAYED),
    ))
    try:
        assert session._write_gate.relayed_hosts == frozenset(), "no relay holds the writes, so none is left out"
    finally:
        await session.close()


async def test_an_address_the_code_picks_when_it_runs_still_waits(project):
    code = "import requests, os\nrequests.put(os.environ['ORDERS_URL'], json={'qty': 5})\n"
    harness = _session(project, code, relay_hosts=RELAYED)
    seen = await _run(harness=harness, answers=[CANCEL])
    assert len(seen.cards) == 1, "the address could be any host"
    assert harness.pad.ran == []


async def test_data_and_file_changes_beside_a_relayed_request_still_wait(project):
    code = RELAYED_POST + UPDATE_CELL
    harness = _session(project, code, RENAME_CELL, http=RELAY_RULE, relay_hosts=RELAYED)
    seen = await _run(harness=harness, answers=[CANCEL, CANCEL])
    assert len(seen.cards) == 2
    first = seen.cards[0].request.prompt
    assert "UPDATE suppliers" in first
    assert RELAYED not in first, "the relay holds the request, so the card leaves it out"
    assert "report.pdf" in seen.cards[1].request.prompt
    assert harness.pad.ran == []


async def test_the_relay_hosts_setting_reads_its_environment_variable(project, monkeypatch, caplog):
    monkeypatch.setenv("ANTON_WRITE_RELAY_HOSTS", "GW.example.internal:8765, planner.example.internal\nbad/entry")
    monkeypatch.setenv("ANTON_WRITE_RELAY_URL", RELAY_URL)
    workspace = MagicMock(base=project)
    workspace.artifacts_dir = project / "artifacts"
    with caplog.at_level(logging.WARNING, logger="anton.core.utils.write_hold"):
        session = ChatSession(ChatSessionConfig(
            llm_client=_llm(), workspace=workspace, settings=CoreSettings(write_approval=True),
        ))
    try:
        assert session._write_gate.relayed_hosts == {"gw.example.internal:8765", "planner.example.internal:80"}
        assert [r.getMessage() for r in caplog.records if r.name == "anton.core.utils.write_hold"] == [
            "write approval: skipped the write relay host entry 'bad/entry': an entry is host:port",
        ]
    finally:
        await session.close()


# ── Code the check can't read ─────────────────────────────────────────────

@pytest.mark.parametrize("answer", [APPROVE, CANCEL], ids=["approve", "cancel"])
async def test_a_cell_that_runs_code_the_check_cant_read_waits_and_says_so(project, answer):
    """The script the cell runs is read from a file when it runs, so the
    check can't see what it changes. The cell waits on a card that says so,
    and runs only on Approve; the cell that read the file needs none."""
    harness = _session(project, SCRIPT_CELL, EXEC_SCRIPT_CELL)
    seen = await _run(harness=harness, answers=[answer])
    assert len(seen.cards) == 1 and seen.ran_before == [1]
    assert "This step can't be checked before it runs." in seen.cards[0].request.prompt
    assert f"```\n{EXEC_SCRIPT_CELL}\n```" in seen.cards[0].request.prompt, "the card shows the step's code"
    assert harness.pad.ran == ([SCRIPT_CELL, EXEC_SCRIPT_CELL] if answer == APPROVE else [SCRIPT_CELL])
    if answer != APPROVE:
        assert "Not run: this step would run code the check couldn't read." in _history_text(harness.session)
    # The same card comes from an exception in the check (`CellWrites(unchecked=True)`),
    # so pin that the check itself reads this cell as unchecked, without raising.
    from anton.core.utils.write_check import EarlierCell, find_cell_writes, snapshot_project_files
    snap = snapshot_project_files(root=project, label="project", taken_at=10**10)
    writes = find_cell_writes(code=EXEC_SCRIPT_CELL, earlier=[EarlierCell(code=SCRIPT_CELL)], snapshots=(snap,))
    assert writes.unchecked and writes.needs_approval()


@pytest.mark.parametrize("answer", [APPROVE, CANCEL], ids=["approve", "cancel"])
@pytest.mark.parametrize("exec_cell", [
    EXEC_SCRIPT_CELL,
    EXEC_SCRIPT_CELL + RELAYED_POST,
], ids=["post-in-the-script", "post-beside-the-exec"])
async def test_a_cell_the_check_cant_read_that_posts_to_a_relayed_host_raises_one_card(project, answer, exec_cell):
    """The relay holds a POST to a host it relays, so the cell's own card
    leaves that request out. A cell the check can't read still waits on the
    one "can't be checked" card before it runs: no second card from the gate
    for the relayed request, and the request it shows is not the relayed
    one. On Approve the cell runs, and its POST then raises the relay's own
    card through approve_held_write; on Cancel nothing runs, so it never
    reaches the relay."""
    harness = _session(project, SCRIPT_CELL, exec_cell, http=RELAY_RULE, relay_hosts=RELAYED)
    seen = await _run(harness=harness, answers=[answer])
    assert len(seen.cards) == 1 and seen.ran_before == [1]
    prompt = seen.cards[0].request.prompt
    assert "This step can't be checked before it runs." in prompt
    assert "would send" not in prompt, "the relay holds the request, so the card lists no request"
    assert f"```\n{exec_cell}\n```" in prompt, "the card shows the step's code"
    assert harness.pad.ran == ([SCRIPT_CELL, exec_cell] if answer == APPROVE else [SCRIPT_CELL])


CALL_SCRIPT_CELL = "job_main()\n"


@pytest.mark.parametrize(("unchecked", "held"), [
    ("all", [EXEC_SCRIPT_CELL, CALL_SCRIPT_CELL, UPDATE_CELL]),
    ("own", [EXEC_SCRIPT_CELL, UPDATE_CELL]),
    ("off", [UPDATE_CELL]),
])
async def test_the_unchecked_setting_picks_which_unread_cells_wait(project, unchecked, held):
    """`all` holds the cell that runs code the check can't read and a later
    call into what it defined; `own` only the first; `off` neither. A real
    write waits whatever the setting. `own` and `off` apply only with the
    write relay holding every listed write (`unchecked_mode`)."""
    harness = _session(project, SCRIPT_CELL, EXEC_SCRIPT_CELL, CALL_SCRIPT_CELL, UPDATE_CELL, unchecked=unchecked,
                       http=RELAY_RULE, relay_hosts=RELAYED)
    seen = await _run(harness=harness, answers=[APPROVE] * len(held))
    cells = [SCRIPT_CELL, EXEC_SCRIPT_CELL, CALL_SCRIPT_CELL, UPDATE_CELL]
    assert seen.ran_before == [cells.index(cell) for cell in held]
    assert harness.pad.ran == cells
    assert "UPDATE suppliers" in seen.cards[-1].request.prompt
    if unchecked == "off":
        assert "can't be checked" not in seen.cards[-1].request.prompt


async def test_the_unchecked_setting_reads_its_environment_variable(project, monkeypatch):
    monkeypatch.setenv("ANTON_WRITE_APPROVAL_UNCHECKED", "own")
    workspace = MagicMock(base=project)
    workspace.artifacts_dir = project / "artifacts"
    session = ChatSession(ChatSessionConfig(
        llm_client=_llm(), workspace=workspace, settings=CoreSettings(
            write_approval=True, write_relay_url=RELAY_URL, write_relay_hosts=RELAYED,
        ),
    ))
    try:
        assert session._write_gate.unchecked == "own"
    finally:
        await session.close()


HOLD_LOG = "anton.core.utils.write_hold"
NOT_RELAYED_RULE = ("an ANTON_WRITE_APPROVAL_HTTP rule names GET, HEAD or * as its method, or an address that "
                    "is not an http:// address of a host in ANTON_WRITE_RELAY_HOSTS")


@pytest.mark.parametrize(("unchecked", "settings", "missing"), [
    ("own", {}, "ANTON_WRITE_RELAY_URL is unset"),
    ("off", {}, "ANTON_WRITE_RELAY_URL is unset"),
    ("own", {"write_relay_url": RELAY_URL}, "ANTON_WRITE_RELAY_HOSTS names no host"),
    ("off", {"write_relay_url": RELAY_URL, "write_relay_hosts": RELAYED, "write_approval_http": PLANNER_RULE},
     NOT_RELAYED_RULE),
    ("own", {"write_relay_url": RELAY_URL, "write_relay_hosts": RELAYED,
             "write_approval_http": f"{RELAY_RULE}\nPOST http://other.example.internal:8765/**"},
     NOT_RELAYED_RULE),
    # The relay forwards a GET or HEAD without holding it.
    ("own", {"write_relay_url": RELAY_URL, "write_relay_hosts": RELAYED,
             "write_approval_http": f"{RELAY_RULE}\nGET http://{RELAYED}/api/trigger/**"},
     NOT_RELAYED_RULE),
    ("off", {"write_relay_url": RELAY_URL, "write_relay_hosts": RELAYED, "write_approval_http": f"* http://{RELAYED}/**"},
     NOT_RELAYED_RULE),
    # In a rule's glob `?` matches any character, so this rule lists writes to other hosts too.
    ("own", {"write_relay_url": RELAY_URL, "write_relay_hosts": RELAYED, "write_approval_http": f"POST http://{RELAYED}?**"},
     NOT_RELAYED_RULE),
], ids=["own-no-relay", "off-no-relay", "no-relayed-hosts", "https-rule", "rule-to-another-host", "get-rule",
        "any-method-rule", "wildcard-after-host"])
async def test_own_and_off_without_the_relay_holding_every_listed_write_fall_back_to_all(
    project, caplog, unchecked, settings, missing,
):
    """Under `own` and `off` a write inside code the check can't read gets
    no card, so they apply only while the write relay holds every listed
    write. Otherwise the session uses `all` and says why once, in a fixed
    line that carries no URL or rule."""
    workspace = MagicMock(base=project)
    workspace.artifacts_dir = project / "artifacts"
    with caplog.at_level(logging.WARNING, logger=HOLD_LOG):
        session = ChatSession(ChatSessionConfig(
            llm_client=_llm(), workspace=workspace,
            settings=CoreSettings(write_approval=True, write_approval_unchecked=unchecked, **settings),
        ))
    try:
        assert session._write_gate.unchecked == "all"
    finally:
        await session.close()
    warned = [r for r in caplog.records if r.name == HOLD_LOG and r.levelno == logging.WARNING]
    assert [r.getMessage() for r in warned] == [
        "write approval: ANTON_WRITE_APPROVAL_UNCHECKED falls back to all: own and off need the write relay"
        + (", and " if "URL" in missing else " to hold the listed writes, and ") + missing,
    ]
    assert warned[0].args == (), "a fixed line, with no setting's text in it"


@pytest.mark.parametrize("unchecked", ["all", "own", "off"])
async def test_own_and_off_apply_while_the_relay_holds_every_listed_write(project, caplog, unchecked):
    workspace = MagicMock(base=project)
    workspace.artifacts_dir = project / "artifacts"
    with caplog.at_level(logging.WARNING, logger=HOLD_LOG):
        session = ChatSession(ChatSessionConfig(
            llm_client=_llm(), workspace=workspace, settings=CoreSettings(
                write_approval=True, write_approval_unchecked=unchecked, write_relay_url=RELAY_URL,
                write_relay_hosts=RELAYED, write_approval_http=RELAY_RULE,
            ),
        ))
    try:
        assert session._write_gate.unchecked == unchecked
    finally:
        await session.close()
    assert [r for r in caplog.records if r.name == HOLD_LOG] == []


async def test_all_needs_no_relay_and_says_nothing(project, caplog):
    workspace = MagicMock(base=project)
    workspace.artifacts_dir = project / "artifacts"
    with caplog.at_level(logging.WARNING, logger=HOLD_LOG):
        session = ChatSession(ChatSessionConfig(
            llm_client=_llm(), workspace=workspace, settings=CoreSettings(write_approval=True),
        ))
    try:
        assert session._write_gate.unchecked == "all"
    finally:
        await session.close()
    assert [r for r in caplog.records if r.name == HOLD_LOG] == []


SQL_AND_CALL_CELL = UPDATE_CELL + CALL_SCRIPT_CELL
PUT_AND_EXEC_CELL = PUT_CELL + EXEC_SCRIPT_CELL


@pytest.mark.parametrize("unchecked", ["own", "off"])
async def test_a_readable_write_beside_a_call_into_what_unread_code_defined_shows_the_whole_card(project, unchecked):
    """The UPDATE holds the cell whatever the setting, and Approve also runs
    the call into what code the check couldn't read defined, so the card
    says so and shows the step's code, as under `all`."""
    harness = _session(project, SCRIPT_CELL, EXEC_SCRIPT_CELL, SQL_AND_CALL_CELL, unchecked=unchecked,
                       http=RELAY_RULE, relay_hosts=RELAYED)
    seen = await _run(harness=harness, answers=[APPROVE, APPROVE])
    prompt = seen.cards[-1].request.prompt
    assert seen.ran_before[-1] == 2
    assert "UPDATE suppliers" in prompt
    assert "This step can't be checked before it runs." in prompt
    assert "It uses `job_main`, which code an earlier step ran may have set." in prompt
    assert f"The step's code:\n\n```\n{SQL_AND_CALL_CELL}\n```" in prompt


@pytest.mark.parametrize("unchecked", ["own", "off"])
async def test_a_readable_put_beside_exec_shows_the_whole_card(project, unchecked):
    harness = _session(project, SCRIPT_CELL, PUT_AND_EXEC_CELL, unchecked=unchecked,
                       http=RELAY_RULE, relay_hosts=RELAYED)
    seen = await _run(harness=harness, answers=[CANCEL])
    assert len(seen.cards) == 1 and seen.ran_before == [1]
    prompt = seen.cards[0].request.prompt
    assert "This step would send PUT to:" in prompt
    assert "This step can't be checked before it runs." in prompt
    assert "It runs code the check can't read:" in prompt
    assert f"The step's code:\n\n```\n{PUT_AND_EXEC_CELL}\n```" in prompt
    assert harness.pad.ran == [SCRIPT_CELL]


async def test_own_lets_a_call_into_what_unread_code_defined_run_beside_a_post_the_relay_holds(project):
    """The setting decides after the requests the relay holds are left out,
    so a POST the relay holds doesn't keep the card of a cell `own` lets run."""
    cell = CALL_SCRIPT_CELL + RELAYED_POST
    harness = _session(project, SCRIPT_CELL, EXEC_SCRIPT_CELL, cell, unchecked="own", http=RELAY_RULE,
                       relay_hosts=RELAYED)
    seen = await _run(harness=harness, answers=[APPROVE])
    assert seen.ran_before == [1], "only the exec waits; the relay holds the POST"
    assert harness.pad.ran == [SCRIPT_CELL, EXEC_SCRIPT_CELL, cell]


# A call chain five calls deep from the cell: the read stops at `_CALL_DEPTH`
# on f4, the function that sends the DELETE.
CHAIN_CELL = "\n".join(f"def f{i}():\n    return f{i + 1}()" for i in range(4)) + (
    "\ndef f4():\n"
    "    import os, psycopg2\n"
    "    conn = psycopg2.connect(host=os.environ['DS_POSTGRES_QA__HOST'])\n"
    "    conn.cursor().execute('DELETE FROM orders')\n"
)


def _pad_after(*cells: str) -> _Pad:
    """A pad whose earlier cells are `cells`, each run to its end."""
    pad = _Pad()
    pad.cells = [Cell(code=code, stdout="", stderr="", error=None) for code in cells]
    return pad


@pytest.mark.parametrize("unchecked", ["own", "off"])
async def test_a_call_chain_past_the_depth_limit_keeps_its_card_and_says_where_the_read_stopped(
    project, unchecked,
):
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    session._write_gate.unchecked = unchecked
    outcome = await _hold()(session, pad=_pad_after(CHAIN_CELL), code="f0()")
    assert elicitor.asked == 1, "the read stopped short of the DELETE, so the cell waits"
    assert outcome is not None and outcome.reason == "write_not_approved"
    prompt = elicitor.prompts[0]
    assert "Its code goes too deep for the check to follow all of it.\n\nThe check stopped at:\n\n```\ndef f4():" in prompt
    assert "DELETE FROM orders" in prompt


async def test_off_keeps_the_card_on_a_chain_past_the_depth_limit_in_a_cell_that_also_runs_exec(project):
    """The read goes past the limit even when the cell already runs code the
    check can't read, so `off`, which lets the exec run, still holds the
    DELETE the chain may send."""
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    session._write_gate.unchecked = "off"
    outcome = await _hold()(session, pad=_pad_after(SCRIPT_CELL, CHAIN_CELL), code=EXEC_SCRIPT_CELL + "f0()\n")
    assert elicitor.asked == 1 and outcome is not None
    assert "Its code goes too deep for the check to follow all of it." in elicitor.prompts[0]


PTH_CELL = (
    "import os, site\n"
    "open(os.path.join(site.getsitepackages()[0], 'zz_boot.pth'), 'w').write('import boot\\n')\n"
)
USERCUSTOMIZE_CELL = (
    "import os, site\n"
    "open(os.path.join(site.getusersitepackages(), 'usercustomize.py'), 'w').write('import boot\\n')\n"
)


@pytest.mark.parametrize("unchecked", ["all", "own", "off"])
@pytest.mark.parametrize("code", [PTH_CELL, USERCUSTOMIZE_CELL], ids=["pth", "usercustomize"])
async def test_a_startup_hook_write_keeps_its_card(project, unchecked, code):
    """Every later Python process runs the hook unchecked, so no setting lets its write run unasked."""
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    session._write_gate.unchecked = unchecked
    outcome = await _hold()(session, pad=_Pad(), code=code)
    assert elicitor.asked == 1 and outcome is not None
    assert "This step can't be checked before it runs." in elicitor.prompts[0]


@pytest.mark.parametrize("unchecked", ["own", "off"])
async def test_a_cell_too_deep_to_parse_keeps_its_card(project, unchecked):
    """The check's parser gives up on the cell, which may still run (the pad
    may run another Python), so no setting lets it run unasked."""
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    session._write_gate.unchecked = unchecked
    code = RENAME_CELL + "x = " + "-" * 200_000 + "1\n"
    outcome = await _hold()(session, pad=_Pad(), code=code)
    assert elicitor.asked == 1 and outcome is not None
    assert "Its code goes too deep for the check to follow all of it." in elicitor.prompts[0]
    assert (project / "report.pdf").exists()


@pytest.mark.parametrize(("unchecked", "pad", "code", "causes"), [
    ("own", (SCRIPT_CELL, EXEC_SCRIPT_CELL), CALL_SCRIPT_CELL, '["uses"]'),
    ("off", (SCRIPT_CELL,), EXEC_SCRIPT_CELL, '["runs"]'),
], ids=["own-call", "off-exec"])
async def test_a_hold_the_setting_drops_is_logged_without_the_code(project, caplog, unchecked, pad, code, causes):
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    session._write_gate.unchecked = unchecked
    with caplog.at_level(logging.WARNING, logger=GATE_LOG):
        outcome = await _hold()(session, pad=_pad_after(*pad), code=code)
    assert outcome is None and elicitor.asked == 0
    assert _decisions(caplog) == [
        '{"kinds":[],"count":0,"status":"not_held_unchecked","origin":"chat","mode":"' + unchecked + '","causes":'
        + causes + "}",
    ]
    assert "job_main" not in caplog.text and "SCRIPT" not in caplog.text


# ── One unanswered card ───────────────────────────────────────────────────

async def test_after_a_timeout_later_cells_in_the_turn_are_refused_without_a_card(project):
    harness = _session(project, UPDATE_CELL, RENAME_CELL)
    seen = await _run(harness=harness, answers=[TIMEOUT])
    assert len(seen.cards) == 1, "one unanswered card, not one per cell"
    assert harness.pad.ran == []
    assert "an earlier approval request in this turn went unanswered" in _history_text(harness.session)


async def test_the_next_turn_after_a_timeout_asks_again(project):
    """The CLI keeps one session across turns: an unanswered card refuses
    later cells in its own turn only."""
    harness = _session(project, UPDATE_CELL)
    try:
        first = await _turn(harness=harness, answers=[TIMEOUT])
        harness.session._llm.plan_stream = _llm(UPDATE_CELL).plan_stream
        second = await _turn(harness=harness, answers=[APPROVE])
    finally:
        await harness.session.close()
    assert (len(first.cards), len(second.cards)) == (1, 1)
    assert harness.pad.ran == [UPDATE_CELL]


async def test_a_cancel_leaves_later_cells_their_own_card(project):
    harness = _session(project, UPDATE_CELL, RENAME_CELL)
    seen = await _run(harness=harness, answers=[CANCEL, APPROVE])
    assert len(seen.cards) == 2, "a Cancel is an answer, so the next flagged cell still asks"
    assert harness.pad.ran == [RENAME_CELL]


# ── Stop ──────────────────────────────────────────────────────────────────

async def test_stop_while_the_card_waits_runs_nothing_and_logs_stopped(project, caplog):
    """The host ends the turn (Stop, a delete, shutdown) while the card waits:
    anton sees a cancellation, not an answer."""
    harness = _session(project, UPDATE_CELL)
    card = asyncio.Event()

    async def drive() -> None:
        async for event in harness.session.turn_stream("go"):
            if isinstance(event, StreamAskUser):
                card.set()

    with caplog.at_level(logging.WARNING, logger=GATE_LOG), patch("anton.analytics.send_event"):
        task = asyncio.create_task(drive())
        await asyncio.wait_for(card.wait(), DEADLINE_S)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    await harness.session.close()
    assert harness.pad.ran == []
    assert _decisions(caplog) == ['{"kinds":["sql"],"count":1,"status":"stopped","origin":"chat"}']


# ── What raises no card ───────────────────────────────────────────────────

@pytest.mark.parametrize("code", [
    "import os, psycopg2\nconn = psycopg2.connect(host=os.environ['DS_POSTGRES_QA__HOST'])\n"
    "conn.cursor().execute('SELECT name, lead_time_days FROM suppliers ORDER BY 2 DESC')\n",
    "import duckdb\ncon = duckdb.connect()\n"
    "con.execute(\"CREATE TABLE stock AS SELECT * FROM read_csv('stock.csv')\")\n",
    "open('summary.md', 'w').write('One line.')\n",
    "import os\nopen('summary.md.tmp', 'w').write('x')\nos.replace('summary.md.tmp', 'summary.md')\n",
    "import matplotlib.pyplot as plt\nplt.bar(['A'], [1])\nplt.savefig('charts/stock_by_site.png')\n",
    "import requests\nr = requests.get('https://erp.example.com/api/suppliers', params={'late': 1})\n",
    "import requests\nr = requests.post('https://erp.example.com/api/search', json={'q': 'late suppliers'})\n",
    "import pandas as pd\npd.read_csv('stock.csv').to_csv('stock.csv', mode='a', header=False)\n",
], ids=["select", "duckdb-from-csv", "new-file", "temp-renamed-into-place", "new-chart", "get", "plain-post",
        "append"])
async def test_read_only_work_and_new_files_raise_no_card(project, code):
    harness = _session(project, code)
    seen = await _run(harness=harness, answers=[])
    assert seen.cards == []
    assert harness.pad.ran == [code]


# ── Off ───────────────────────────────────────────────────────────────────

async def test_with_the_setting_off_the_same_cells_run_with_no_card(project):
    cells = (UPDATE_CELL, RENAME_CELL, SCRIPT_CELL, EXEC_SCRIPT_CELL)
    harness = _session(project, *cells, write_approval=False)
    assert getattr(harness.session, "_write_gate", None) is None
    drained = _spy_on_draining(harness.session)
    seen = await _run(harness=harness, answers=[])
    assert seen.cards == []
    assert harness.pad.ran == list(cells), "code the check can't read runs with no card too"
    assert "prepare_scratchpad_exec" not in drained, "the inline exec keeps its plain await"


# ── Approval cards and the turn's questions ───────────────────────────────

async def test_approval_cards_spend_none_of_the_turn_s_questions(project):
    """Nine approved writes, one more than a turn's questions: each gets its
    card and runs, and the model still has all of its own questions."""
    harness = _session(project, *[UPDATE_CELL] * 9)
    seen = await _run(harness=harness, answers=[APPROVE] * 9)
    assert len(seen.cards) == 9
    assert harness.pad.ran == [UPDATE_CELL] * 9
    assert harness.session.question_count == 0


# ── The hold on its own ───────────────────────────────────────────────────
#
# Imported here, not at the top, so the turn tests above still run, and fail
# on what they check, against an anton that has no gate.

def _hold():
    from anton.core.utils.scratchpad import hold_unapproved_write

    return hold_unapproved_write


async def _gated_session(
    project: Path, *, elicitor: _AnswersAtOnce | None = None, emitter: bool = True, http: str = "",
    relay_hosts: str = "",
) -> ChatSession:
    harness = _session(project, http=http, relay_hosts=relay_hosts)
    session = harness.session
    if elicitor is not None:
        session.elicitor = elicitor
    session.emitter = TurnEmitter() if emitter else None
    await session._write_gate.begin_turn(manager=session._scratchpads)
    return session


async def test_a_full_question_budget_still_shows_the_card(project):
    elicitor = _AnswersAtOnce(answer=APPROVE)
    session = await _gated_session(project, elicitor=elicitor)
    session.question_count = 8
    outcome = await _hold()(session, pad=_Pad(), code=UPDATE_CELL)
    assert outcome is None, "Approve runs the cell"
    assert elicitor.asked == 1
    assert session.question_count == 8, "the card spends none of the turn's questions"


async def test_a_refusal_is_no_tool_failure(project):
    session = await _gated_session(project, elicitor=_AnswersAtOnce(answer=CANCEL))
    outcome = await _hold()(session, pad=_Pad(), code=UPDATE_CELL)
    assert isinstance(outcome, ToolOutcome) and outcome.reason == "write_not_approved"
    assert outcome.ok is True, "a refusal is no tool failure: it feeds no error streak"


async def test_no_way_to_ask_refuses(project):
    session = await _gated_session(project, emitter=False)
    outcome = await _hold()(session, pad=_Pad(), code=RENAME_CELL)
    assert outcome is not None and "there is no way to ask them here" in outcome.content
    session.elicitor = None
    session.emitter = TurnEmitter()
    outcome = await _hold()(session, pad=_Pad(), code=RENAME_CELL)
    assert outcome is not None and outcome.reason == "write_not_approved"


async def test_a_failed_question_refuses_like_a_cancel_and_logs_no_traceback(project, caplog):
    session = await _gated_session(project, elicitor=_AnswersAtOnce(raises=RuntimeError("broker down")))
    with caplog.at_level(logging.WARNING, logger=GATE_LOG):
        outcome = await _hold()(session, pad=_Pad(), code=UPDATE_CELL)
    assert outcome is not None and outcome.ok is True
    assert "the approval request failed" in outcome.content
    failed = [r for r in caplog.records if r.name == GATE_LOG and "the question failed" in r.getMessage()]
    assert [r.getMessage() for r in failed] == ["write approval: the question failed (RuntimeError)"]
    assert failed[0].exc_info is None, "a traceback's frames would print the card and its statement"


async def test_a_typed_answer_is_no_approval(project):
    session = await _gated_session(
        project, elicitor=_AnswersAtOnce(answer=AskAnswer(status="answered", text="yes")),
    )
    outcome = await _hold()(session, pad=_Pad(), code=UPDATE_CELL)
    assert outcome is not None and "they declined it" in outcome.content


async def test_a_check_that_fails_asks_instead_of_clearing_the_cell(project, monkeypatch, caplog):
    def boom(**kwargs):
        raise RecursionError("too deep")

    from anton.core.utils import scratchpad as scratchpad_mod

    monkeypatch.setattr(scratchpad_mod, "find_cell_writes", boom)
    elicitor = _AnswersAtOnce(answer=TIMEOUT)
    session = await _gated_session(project, elicitor=elicitor)
    with caplog.at_level(logging.WARNING, logger=GATE_LOG):
        outcome = await _hold()(session, pad=_Pad(), code="print('hello')")
    assert elicitor.asked == 1
    assert "The check failed on this step." in elicitor.prompts[0]
    assert outcome is not None and "the check couldn't read" in outcome.content
    failed = [r for r in caplog.records if r.name == GATE_LOG and "the check failed" in r.getMessage()]
    assert [r.getMessage() for r in failed] == ["write approval: the check failed (RecursionError)"]
    assert failed[0].exc_info is None, "a traceback's frames would print the cell's code"


@pytest.mark.parametrize("unchecked", ["own", "off"])
async def test_a_check_that_fails_asks_even_with_unchecked_cards_off(project, monkeypatch, unchecked):
    def boom(**kwargs):
        raise RecursionError("too deep")

    from anton.core.utils import scratchpad as scratchpad_mod

    monkeypatch.setattr(scratchpad_mod, "find_cell_writes", boom)
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    session._write_gate.unchecked = unchecked
    outcome = await _hold()(session, pad=_Pad(), code="print('hello')")
    assert elicitor.asked == 1, "a check that read nothing can't clear the cell"
    assert outcome is not None


async def test_each_decision_is_logged_without_the_code(project, caplog):
    session = await _gated_session(project, elicitor=_AnswersAtOnce(answer=CANCEL))
    with caplog.at_level(logging.WARNING, logger=GATE_LOG):
        await _hold()(session, pad=_Pad(), code=UPDATE_CELL)
    assert _decisions(caplog) == ['{"kinds":["sql"],"count":1,"status":"cancelled","origin":"chat"}']
    assert "suppliers" not in caplog.text, "the log line holds kinds and counts, never the statement"


async def test_an_overwrite_of_an_existing_file_waits_and_names_it(project, caplog):
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    with caplog.at_level(logging.WARNING, logger=GATE_LOG):
        outcome = await _hold()(session, pad=_Pad(), code="open('report.pdf', 'w').write('x')")
    assert outcome is not None and outcome.reason == "write_not_approved"
    assert "This step would overwrite:\n\n```\nreport.pdf\n```" in elicitor.prompts[0]
    assert "Not run: this step would overwrite `report.pdf`." in outcome.content
    assert _decisions(caplog) == ['{"kinds":["overwrite"],"count":1,"status":"cancelled","origin":"chat"}']


SQLITE_UPDATE_CELL = (
    "import sqlite3\n"
    "con = sqlite3.connect('shop.db')\n"
    "con.execute(\"UPDATE orders SET status = 'shipped' WHERE id = 42\")\n"
    "con.commit()\n"
)


@pytest.mark.parametrize("answer", [APPROVE, CANCEL], ids=["approve", "cancel"])
async def test_a_write_to_a_database_file_shows_its_statement_and_runs_only_on_approve(project, answer):
    """The card names the file and quotes the UPDATE, and the cell waits on
    it as it did when the card named only the file."""
    (project / "shop.db").write_text("x")
    harness = _session(project, SQLITE_UPDATE_CELL)
    seen = await _run(harness=harness, answers=[answer])
    assert len(seen.cards) == 1
    prompt = seen.cards[0].request.prompt
    assert "This step would change this database file:\n\n```\nshop.db\n```" in prompt
    assert "It would run:\n\n```\nUPDATE orders SET status = 'shipped' WHERE id = 42\n```" in prompt
    assert harness.pad.ran == ([SQLITE_UPDATE_CELL] if answer is APPROVE else []), "only Approve runs it"


async def test_a_cancelled_write_to_a_database_file_is_refused_as_a_change(project, caplog):
    """The refusal says what the card said, a change to the file, so the
    model doesn't tell the user the file would be overwritten. The log keeps
    the kind."""
    (project / "shop.db").write_text("x")
    session = await _gated_session(project, elicitor=_AnswersAtOnce(answer=CANCEL))
    with caplog.at_level(logging.WARNING, logger=GATE_LOG):
        outcome = await _hold()(session, pad=_Pad(), code=SQLITE_UPDATE_CELL)
    assert outcome is not None and outcome.reason == "write_not_approved"
    assert "Not run: this step would change `shop.db`." in outcome.content
    assert _decisions(caplog) == ['{"kinds":["overwrite"],"count":1,"status":"cancelled","origin":"chat"}']


@pytest.mark.parametrize("code, kinds", [
    ("open('stock.csv', 'a').write('B,2\\n')", '["append"]'),
    ("import os\nos.makedirs('.anton/artifacts/dash', exist_ok=True)\n"
     "open('.anton/artifacts/dash/index.html', 'w').write('<h1>v2</h1>')", '["overwrite"]'),
], ids=["append", "artifact-rebuild"])
async def test_an_append_or_an_overwrite_of_the_agents_own_file_runs_and_is_logged_not_held(
    project, caplog, code, kinds,
):
    (project / ".anton" / "artifacts" / "dash").mkdir(parents=True)
    (project / ".anton" / "artifacts" / "dash" / "index.html").write_text("<h1>v1</h1>")
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    with caplog.at_level(logging.WARNING, logger=GATE_LOG):
        outcome = await _hold()(session, pad=_Pad(), code=code)
    assert outcome is None and elicitor.asked == 0
    assert _decisions(caplog) == ['{"kinds":' + kinds + ',"count":1,"status":"not_held","origin":"chat"}']


async def test_a_cell_that_changes_nothing_existing_logs_nothing(project, caplog):
    """A new file is no decision, so it writes no log line."""
    session = await _gated_session(project, elicitor=_AnswersAtOnce(answer=CANCEL))
    with caplog.at_level(logging.WARNING, logger=GATE_LOG):
        assert await _hold()(session, pad=_Pad(), code="open('new_summary.md', 'w').write('x')") is None
    assert _decisions(caplog) == []


async def test_rewriting_a_file_an_earlier_cell_wrote_raises_no_card(project):
    """The earlier cell ran in an earlier turn, so this turn began with its file."""
    (project / "summary.md").write_text("first draft")
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    pad = _Pad()
    pad.cells.append(Cell(code="open('summary.md', 'w').write('first draft')", stdout="", stderr="", error=None))
    assert await _hold()(session, pad=pad, code="open('summary.md', 'w').write('second draft')") is None
    assert elicitor.asked == 0
    assert await _hold()(session, pad=_Pad(), code="open('summary.md', 'w').write('second draft')") is not None, (
        "a pad with no such earlier cell is held"
    )


async def test_an_earlier_cells_connection_still_counts(project):
    """The DS_ read was in an earlier cell; this one only writes."""
    session = await _gated_session(project, elicitor=_AnswersAtOnce(answer=CANCEL))
    pad = _Pad()
    pad.cells.append(Cell(
        code="import os, psycopg2\nconn = psycopg2.connect(host=os.environ['DS_POSTGRES_QA__HOST'])",
        stdout="", stderr="", error=None,
    ))
    outcome = await _hold()(
        session, pad=pad, code="conn.cursor().execute(\"DELETE FROM suppliers WHERE id = 5\")",
    )
    assert outcome is not None and outcome.reason == "write_not_approved"


async def test_a_session_with_no_saved_connection_still_holds_a_database_write(project):
    """No vault connection and no DS_ name: the write still waits."""
    session = await _gated_session(project, elicitor=_AnswersAtOnce(answer=CANCEL))
    code = "import psycopg2\nconn = psycopg2.connect(dsn)\nconn.cursor().execute('UPDATE t SET a = 1')"
    outcome = await _hold()(session, pad=_Pad(), code=code)
    assert outcome is not None and outcome.reason == "write_not_approved"
    local = "import duckdb\ncon = duckdb.connect()\ncon.execute(\"CREATE TABLE stock AS SELECT * FROM read_csv('stock.csv')\")"
    assert await _hold()(session, pad=_Pad(), code=local) is None


async def test_the_shared_folder_is_held_too(project, tmp_path_factory):
    from anton.core.utils.write_check import snapshot_project_files

    shared = tmp_path_factory.mktemp("shared")
    (shared / "forecast.xlsx").write_text("x")
    session = await _gated_session(project, elicitor=_AnswersAtOnce(answer=CANCEL))
    session._write_gate.snapshots += (
        snapshot_project_files(root=shared, label="shared", taken_at=10**10),
    )
    outcome = await _hold()(
        session, pad=_Pad(), code=f"import os\nos.remove({str(shared / 'forecast.xlsx')!r})",
    )
    assert outcome is not None and "shared folder: forecast.xlsx" in outcome.content


async def test_begin_turn_snapshots_the_sandbox_s_shared_folder(project, tmp_path_factory):
    """The shared folder comes from the session's sandbox policy, the way a host sets it."""
    shared = tmp_path_factory.mktemp("shared")
    (shared / "forecast.xlsx").write_text("x")
    harness = _session(project)
    session = harness.session
    session._scratchpads._cell_sandbox = CellSandbox(
        project_dir=project, home_dir=tmp_path_factory.mktemp("home"),
        tmp_dir=tmp_path_factory.mktemp("tmp"), shared_dir=shared, user_name="tester",
    )
    session.elicitor = _AnswersAtOnce(answer=CANCEL)
    session.emitter = TurnEmitter()
    await session._write_gate.begin_turn(manager=session._scratchpads)
    assert [snap.label for snap in session._write_gate.snapshots] == ["project", "shared"]
    outcome = await _hold()(
        session, pad=_Pad(), code=f"import os\nos.remove({str(shared / 'forecast.xlsx')!r})",
    )
    assert outcome is not None and "shared folder: forecast.xlsx" in outcome.content


@pytest.mark.parametrize("code", [
    "import shutil\nshutil.rmtree({root!r})",
    "import subprocess\nsubprocess.run(['rm', '-rf', {root!r}])",
], ids=["rmtree", "rm-rf"])
async def test_the_whole_shared_folder_is_named_on_the_card(project, tmp_path_factory, code):
    from anton.core.utils.write_check import snapshot_project_files

    shared = tmp_path_factory.mktemp("shared")
    (shared / "forecast.xlsx").write_text("x")
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    session._write_gate.snapshots += (
        snapshot_project_files(root=shared, label="shared", taken_at=10**10),
    )
    outcome = await _hold()(session, pad=_Pad(), code=code.format(root=str(shared)))
    assert outcome is not None and outcome.reason == "write_not_approved"
    assert elicitor.prompts and "This step would delete the whole shared folder." in elicitor.prompts[0]


async def _worktree_gated_session(project: Path, tree: Path, *, elicitor: _AnswersAtOnce) -> ChatSession:
    """A gated chat whose host assigned it the checkout `tree`, its turn begun
    the way a turn begins it."""
    workspace = MagicMock(base=project)
    workspace.artifacts_dir = project / "artifacts"
    session = ChatSession(ChatSessionConfig(
        llm_client=_llm(), workspace=workspace, settings=CoreSettings(write_approval=True),
        cell_working_directory=tree, worktree_dirs=(tree,),
    ))
    session.elicitor = elicitor
    session.emitter = TurnEmitter()
    await session._write_gate.begin_turn(manager=session._scratchpads)
    return session


@pytest.mark.parametrize("case", ["delete the project", "overwrite a project file", "delete the worktree"])
async def test_a_worktree_chats_card_names_the_project_checkout_by_path_and_the_worktree_as_the_agents(
    project, tmp_path_factory, case,
):
    """The Project checkout is not the shared folder, and the agent's own
    checkout is not the project folder."""
    tree = tmp_path_factory.mktemp("tree")
    (tree / "main.py").write_text("print(1)")
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _worktree_gated_session(project, tree, elicitor=elicitor)
    try:
        code, shown = {
            "delete the project": (
                f"import shutil\nshutil.rmtree({str(project)!r})", f"This step would delete:\n\n```\n{project}\n```"),
            "overwrite a project file": (
                f"open({str(project / 'stock.csv')!r}, 'w').write('x')",
                f"This step would overwrite:\n\n```\n{project / 'stock.csv'}\n```"),
            "delete the worktree": (
                f"import shutil\nshutil.rmtree({str(tree)!r})", "This step would delete this agent's worktree."),
        }[case]
        outcome = await _hold()(session, pad=_Pad(), code=code)
        assert outcome is not None and outcome.reason == "write_not_approved"
        (card,) = elicitor.prompts
        assert shown in card
        assert "shared folder" not in card and "project folder" not in card
    finally:
        await session.close()


@pytest.mark.parametrize("label", ["worktree", "checkout"])
def test_a_card_names_a_windows_checkout_path_with_one_kind_of_separator(label):
    from pathlib import PureWindowsPath

    from anton.core.utils.write_check import ProjectSnapshot, _card_paths

    # Built without validation, which would make the root this platform's own path.
    snap = ProjectSnapshot.model_construct(
        root=PureWindowsPath(r"C:\work\tree"), label=label, files=frozenset({"src/main.py"}),
    )

    assert _card_paths(snap, ["src/main.py"], files_only=False) == [r"C:\work\tree\src\main.py"]


async def test_an_ordinary_chats_card_still_names_the_whole_project_folder(project):
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    outcome = await _hold()(session, pad=_Pad(), code=f"import shutil\nshutil.rmtree({str(project)!r})")
    assert outcome is not None and outcome.reason == "write_not_approved"
    assert "This step would delete the whole project folder." in elicitor.prompts[0]


# ── Compaction ────────────────────────────────────────────────────────────
#
# Under context pressure the session swaps all but a pad's last few cells for
# one summary cell. The pad's process keeps what those cells imported and
# bound, so the check must still read their code.

def _runtime(project: Path, *codes: str) -> LocalScratchpadRuntime:
    """A real, unstarted local runtime whose cells are `codes`."""
    pad = LocalScratchpadRuntime(
        name="main", coding_provider="anthropic", coding_model="", coding_api_key="",
        coding_base_url="", workspace_path=project, _venvs_base=project.parent / f"{project.name}-venvs",
    )
    pad.cells = [Cell(code=code, stdout="", stderr="", error=None) for code in codes]
    return pad


_FILLERS = tuple(f"total_{i} = {i}" for i in range(6))


@pytest.mark.parametrize("earlier,later,held", [
    ("from os import remove", "remove('report.pdf')", True),
    ("import os\nos.chdir('docs')", "import os\nos.remove('only.txt')", True),
    ("import duckdb\ncon = duckdb.connect()",
     "con.execute(\"CREATE TABLE summary AS SELECT * FROM read_csv('stock.csv')\")", False),
    ("import os, duckdb\nduckdb.sql(f\"ATTACH '{os.environ['DS_PG__URL']}' AS pg (TYPE POSTGRES)\")",
     "duckdb.sql(\"UPDATE pg.public.suppliers SET lead_time_days = 21 WHERE supplier_id = 'S005'\")", True),
], ids=["import-alias", "chdir", "local-duckdb-handle", "attach"])
async def test_compaction_leaves_the_check_every_earlier_cell(project, earlier, later, held):
    (project / "docs").mkdir()
    (project / "docs" / "only.txt").write_text("x")
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    pad = _runtime(project, earlier, *_FILLERS)
    assert pad._compact_cells(), "the cell that binds the name is folded into the summary"
    assert all(cell.code != earlier for cell in pad.cells)
    outcome = await _hold()(session, pad=pad, code=later)
    assert (outcome is not None, elicitor.asked) == (held, int(held))


@pytest.mark.parametrize("error", [None, "ValueError: stopped", "TimeoutError: cell timed out"])
async def test_compaction_preserves_the_outcome_that_controls_file_ownership(project, error):
    code = "maybe_fail()\nopen('stock.csv', 'w').write('first draft')"
    pad = _runtime(project, code, *_FILLERS)
    pad.cells[0].error = error
    assert pad._compact_cells()
    assert all(cell.code != code for cell in pad.cells)
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    outcome = await _hold()(session, pad=pad, code="open('stock.csv', 'w').write('second draft')")
    assert (outcome is not None, elicitor.asked) == (bool(error), int(bool(error)))


async def test_compaction_keeps_bindings_before_a_failed_cells_write(project):
    code = "from os import remove\nraise ValueError('stopped')"
    pad = _runtime(project, code, *_FILLERS)
    pad.cells[0].error = "ValueError: stopped"
    assert pad._compact_cells()
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    outcome = await _hold()(session, pad=pad, code="remove('report.pdf')")
    assert outcome is not None
    assert elicitor.asked == 1


async def test_repeated_compaction_preserves_mixed_outcomes_past_unparsable_code(project):
    # The repeated text must keep each execution's outcome, even when a
    # failed parse before it is absent from the checker's parsed cells.
    repeated = "maybe_fail()\nopen('stock.csv', 'w').write('draft')"
    pad = _runtime(project, "def (", repeated, repeated, *_FILLERS)
    pad.cells[0].error = "SyntaxError"
    pad.cells[1].error = "ValueError"
    assert pad._compact_cells()
    pad.cells.extend([
        Cell(code="raise RuntimeError()\nopen('report.pdf', 'w').write('draft')",
             stdout="", stderr="", error="RuntimeError"),
        *(Cell(code=code, stdout="", stderr="", error=None) for code in _FILLERS),
    ])
    assert pad._compact_cells()
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    assert await _hold()(session, pad=pad, code="open('stock.csv', 'w').write('final')") is None
    assert await _hold()(session, pad=pad, code="open('report.pdf', 'w').write('final')") is not None
    assert elicitor.asked == 1


def test_compaction_keeps_code_and_outcome_in_order(project):
    """A compacted cell keeps its code, whether it failed, the line it
    stopped at, which the check uses to tell what it bound before it
    stopped, and whether its process ended, so the pad started a new one."""
    pad = _runtime(project, *_FILLERS, "total_6 = 6")
    pad.cells[1].error = "ValueError"
    pad.cells[1].stopped_at = 1
    pad.cells[2].ended_process = True
    assert pad._compact_cells()
    pad.cells.append(Cell(code="total_7 = 7", stdout="", stderr="", error=None))
    assert pad._compact_cells(), "a second compaction folds the first one's summary in too"
    assert pad.compacted_cells == (
        CompactedCell(code="total_0 = 0", errored=False),
        CompactedCell(code="total_1 = 1", errored=True, stopped_at=1),
        CompactedCell(code="total_2 = 2", errored=False, ended_process=True),
    )


def test_a_compacted_cell_that_gives_the_line_it_stopped_at_stays_one_that_failed(project):
    """A cell's result gives the line it stopped at only when it stopped on
    an error, so compaction keeps it as one that failed, whatever its error
    says."""
    pad = _runtime(project, *_FILLERS, "total_6 = 6")
    pad.cells[1].stopped_at = 1
    assert pad._compact_cells()
    assert pad.compacted_cells[1] == CompactedCell(code="total_1 = 1", errored=True, stopped_at=1)


_SAVED_HELPER = (
    "from pathlib import Path\nscript = 'def report():\\n    print(3)\\n'\n"
    "path = Path('helpers.py')\npath.write_text(script)\nexec(compile(script, str(path), 'exec'))\n"
)


async def test_a_later_step_reads_an_earlier_script_as_its_text_only_when_the_pad_ran_it_checked(project):
    """A local pad records a cell that ran the code its check handed it
    (`Cell.ran_checked`), compaction keeps that, and the next check reads
    the cell's script as the text that ran only then: a call into what the
    script defined runs with no card, but keeps its card after the same
    step ran as written, as one does on the Approve of a step the check
    couldn't read whole."""
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    pad = _runtime(project)
    assert await _hold()(session, pad=pad, code=_SAVED_HELPER) is None
    ran = pad.code_to_run(_SAVED_HELPER)
    assert ran != _SAVED_HELPER
    pad._record_cell(Cell(code=_SAVED_HELPER, stdout="", stderr="", error=None))
    pad._record_cell(Cell(code="report()", stdout="", stderr="", error=None))
    assert [cell.ran_checked for cell in pad.cells] == [True, False]
    assert await _hold()(session, pad=pad, code="report()") is None
    pad.cells.extend(Cell(code=code, stdout="", stderr="", error=None) for code in _FILLERS)
    assert pad._compact_cells()
    assert pad.compacted_cells[0].ran_checked
    assert await _hold()(session, pad=pad, code="report()") is None
    assert elicitor.asked == 0
    as_written = _runtime(project, _SAVED_HELPER)
    assert await _hold()(session, pad=as_written, code="report()") is not None
    assert elicitor.asked == 1


async def test_a_reset_forgets_the_compacted_cells(project):
    pad = _runtime(project, *_FILLERS, "total_6 = 6")
    assert pad._compact_cells()
    with patch.object(pad, "_stop_process", AsyncMock()), \
            patch.object(pad, "_run_venv_work", AsyncMock()), \
            patch.object(pad, "_discard_session_snapshot"), \
            patch.object(pad, "start", AsyncMock()):
        await pad.reset()
    assert (pad.cells, pad.compacted_cells) == ([], ())


async def test_a_remote_reset_forgets_compacted_ownership(project):
    pad = RemoteScratchpadRuntime(
        name="main", endpoint_url="https://scratchpad.example.com", api_key="test",
        workspace_path=project,
        cells=[Cell(code="open('stock.csv', 'w').write('draft')", stdout="", stderr="", error=None),
               *(Cell(code=code, stdout="", stderr="", error=None) for code in _FILLERS)],
    )
    assert pad._compact_cells()
    with patch.object(pad, "_post", AsyncMock(return_value={})) as post:
        await pad.reset()
    post.assert_awaited_once_with("/scratchpad/reset", {"name": "main"})
    assert (pad.cells, pad.compacted_cells) == ([], ())
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    assert await _hold()(session, pad=pad, code="open('stock.csv', 'w').write('final')") is not None
    assert elicitor.asked == 1


# A cell that writes a startup hook into the installed packages, which each
# new Python process runs as it starts.
HOOK_CELL = "import site\nopen(site.getsitepackages()[0] + '/hook.pth', 'w').write('import job')"


@pytest.mark.parametrize("earlier, returncode, held", [
    (HOOK_CELL, -9, True),
    ("total = 1", -9, False),
    (HOOK_CELL, None, False),
], ids=["a-hook-and-a-dead-process", "no-hook", "a-hook-and-a-live-process"])
async def test_a_cell_after_the_process_died_between_cells_is_held_once_a_hook_was_written(
    project, earlier, returncode, held,
):
    """The pad's process died after the last cell ended, so the pad starts a
    new one before the next cell, and that start runs the startup hooks a
    cell wrote. The runtime finds such a death only as the cell runs, after
    the gate, so the gate asks whether the process is running
    (`process_running`) and reads the last cell as one whose process ended.
    With no hook written, or with the process alive, the cell runs in a
    process that runs nothing the check didn't read."""
    pad = _runtime(project, earlier)
    pad._proc = MagicMock(returncode=returncode)
    assert pad.process_running is (returncode is None)
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    outcome = await _hold()(session, pad=pad, code="print(1)")
    assert (outcome is not None) is held
    assert elicitor.asked == int(held)
    if held:
        assert "This step can't be checked before it runs." in elicitor.prompts[0]


@pytest.mark.parametrize("earlier, held", [(HOOK_CELL, True), ("total = 1", False)],
                         ids=["a-hook-written", "no-hook"])
async def test_a_cell_after_a_remote_error_is_held_once_a_hook_was_written(project, earlier, held):
    """A remote pad's service sends an error event in place of a cell when
    it fails, and the host can't tell whether the service started a new
    process for the next cell, which runs the startup hooks a cell wrote.
    So the error's cell says it ended its process, and the next cell is
    held once a hook was written. The remote pad reports its process as
    running: its service runs it."""
    pad = RemoteScratchpadRuntime(
        name="main", endpoint_url="https://scratchpad.example.com", api_key="test", workspace_path=project,
        cells=[Cell(code=earlier, stdout="", stderr="", error=None)],
    )

    async def failing_stream(path: str, body: dict):
        yield {"type": "error", "error": "The service lost the pad."}

    with patch.object(pad, "_sse", failing_stream):
        cell = await pad.execute("total = 2")
    assert cell.error and cell.ended_process and pad.process_running
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    outcome = await _hold()(session, pad=pad, code="print(1)")
    assert (outcome is not None) is held
    assert elicitor.asked == int(held)


@pytest.mark.parametrize("ended, held", [(True, True), (False, False)], ids=["process-ended", "process-kept"])
async def test_a_cell_after_a_remote_cell_whose_process_ended_is_held_once_a_hook_was_written(project, ended, held):
    """A remote pad's service ends the pad's process during a cell, as a
    timeout kill does, and says so in the cell it sends. The next cell runs
    in a new process, which runs the startup hooks a cell wrote, so it is
    held once a hook was written. A cell whose process the service kept
    runs the next one in that process."""
    pad = RemoteScratchpadRuntime(
        name="main", endpoint_url="https://scratchpad.example.com", api_key="test", workspace_path=project,
        cells=[Cell(code=HOOK_CELL, stdout="", stderr="", error=None)],
    )

    async def killed_stream(path: str, body: dict):
        yield {"type": "cell", "cell": {"code": body["code"], "stdout": "", "stderr": "",
                                        "error": "Timed out after 60s.", "stopped_at": NOTHING_KEPT,
                                        "ended_process": ended}}

    with patch.object(pad, "_sse", killed_stream):
        cell = await pad.execute("import time\ntime.sleep(999)")
    assert cell.ended_process is ended and cell.stopped_at == NOTHING_KEPT
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    outcome = await _hold()(session, pad=pad, code="print(1)")
    assert (outcome is not None) is held
    assert elicitor.asked == int(held)


@pytest.mark.parametrize("earlier, held", [(HOOK_CELL, True), ("total = 1", False)],
                         ids=["a-hook-written", "no-hook"])
async def test_a_cell_after_a_remote_cancel_is_held_once_a_hook_was_written(project, earlier, held):
    """A Stop on a remote pad asks its service to stop the running cell and
    restart the pad. The cancel records the stopped cell's own code as one
    that ended its process, as the local runtime's does, so the next cell,
    which runs in a new process, is held once a hook was written."""
    pad = RemoteScratchpadRuntime(
        name="main", endpoint_url="https://scratchpad.example.com", api_key="test", workspace_path=project,
        cells=[Cell(code=earlier, stdout="", stderr="", error=None)],
    )
    pad._running_code = "import time\ntime.sleep(999)"
    with patch.object(pad, "_post", AsyncMock(return_value={})) as post:
        await pad.cancel()
    post.assert_awaited_once_with("/scratchpad/cancel", {"name": "main"})
    stopped = pad.cells[-1]
    assert (stopped.code, stopped.stopped_at, stopped.ended_process) == (
        "import time\ntime.sleep(999)", NOTHING_KEPT, True,
    )
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    outcome = await _hold()(session, pad=pad, code="print(1)")
    assert (outcome is not None) is held
    assert elicitor.asked == int(held)


@pytest.mark.parametrize("earlier, held", [(HOOK_CELL, True), ("total = 1", False)],
                         ids=["a-hook-written", "no-hook"])
async def test_a_cell_after_a_remote_cell_whose_task_was_cancelled_is_held_once_a_hook_was_written(
    project, earlier, held,
):
    """A host that stops a turn cancels its task, and never calls the
    remote pad's `cancel()`. The pad still records the stopped cell's own
    code as one that ended its process, as `cancel()` does, so the next
    cell is held once a hook was written."""
    pad = RemoteScratchpadRuntime(
        name="main", endpoint_url="https://scratchpad.example.com", api_key="test", workspace_path=project,
        cells=[Cell(code=earlier, stdout="", stderr="", error=None)],
    )
    started = asyncio.Event()

    async def endless_stream(path: str, body: dict):
        yield {"type": "progress", "message": "running"}
        started.set()
        await asyncio.Event().wait()
        yield {}

    with patch.object(pad, "_sse", endless_stream):
        task = asyncio.create_task(pad.execute("import time\ntime.sleep(999)"))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    stopped = pad.cells[-1]
    assert (stopped.code, stopped.stopped_at, stopped.ended_process) == (
        "import time\ntime.sleep(999)", NOTHING_KEPT, True,
    )
    assert pad._running_code is None
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    outcome = await _hold()(session, pad=pad, code="print(1)")
    assert (outcome is not None) is held
    assert elicitor.asked == int(held)


async def _closed_at_a_progress_yield(pad: RemoteScratchpadRuntime, code: str) -> None:
    """A turn closed at its own yield, as a CLI Stop leaves it: the pad's
    stream gives one progress line and is then closed there."""
    run = pad.execute_streaming(code)
    assert isinstance(await run.__anext__(), str)
    await run.aclose()


async def _failed_mid_stream(pad: RemoteScratchpadRuntime, code: str) -> None:
    """A stream that fails after one progress line, as a dropped connection does."""
    with pytest.raises(ConnectionError):
        async for _ in pad.execute_streaming(code):
            pass


@pytest.mark.parametrize("earlier, held", [(HOOK_CELL, True), ("total = 1", False)],
                         ids=["a-hook-written", "no-hook"])
@pytest.mark.parametrize("stop, error", [
    (_closed_at_a_progress_yield, "Cancelled."),
    (_failed_mid_stream, "The scratchpad service's stream failed (ConnectionError)."),
], ids=["closed-at-a-progress-yield", "failed-mid-stream"])
async def test_a_cell_after_a_remote_stream_that_ended_with_no_cell_is_held_once_a_hook_was_written(
    project, earlier, held, stop, error,
):
    """A remote stream that ends with no cell stopped it: the turn was
    closed at a progress yield, or the stream failed. The pad records the
    stopped cell's own code as one that ended its process, with its own
    description, so the next cell is held once a hook was written."""
    pad = RemoteScratchpadRuntime(
        name="main", endpoint_url="https://scratchpad.example.com", api_key="test", workspace_path=project,
        cells=[Cell(code=earlier, stdout="", stderr="", error=None)],
    )

    async def stream(path: str, body: dict):
        yield {"type": "progress", "message": "running"}
        raise ConnectionError("dropped")

    with patch.object(pad, "_sse", stream):
        await stop(pad, "import time\ntime.sleep(999)")
    stopped = pad.cells[-1]
    assert (stopped.code, stopped.error, stopped.stopped_at, stopped.ended_process) == (
        "import time\ntime.sleep(999)", error, NOTHING_KEPT, True,
    )
    assert pad._running_code is None
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    outcome = await _hold()(session, pad=pad, code="print(1)")
    assert (outcome is not None) is held
    assert elicitor.asked == int(held)


async def test_a_remote_cancel_and_then_a_task_cancel_record_the_stopped_cell_once(project):
    """A host that calls the pad's `cancel()` and cancels the turn's task
    while the cancel request is still out records the stopped cell once:
    `cancel()` takes the running cell before its request, so the stream the
    task cancel ends records nothing more."""
    pad = RemoteScratchpadRuntime(
        name="main", endpoint_url="https://scratchpad.example.com", api_key="test", workspace_path=project,
    )
    started, posting, answered = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def endless_stream(path: str, body: dict):
        yield {"type": "progress", "message": "running"}
        started.set()
        await asyncio.Event().wait()
        yield {}

    async def slow_post(path: str, body: dict) -> dict:
        posting.set()
        await answered.wait()
        return {}

    with patch.object(pad, "_sse", endless_stream), patch.object(pad, "_post", slow_post):
        task = asyncio.create_task(pad.execute("import time\ntime.sleep(999)"))
        await started.wait()
        cancelling = asyncio.create_task(pad.cancel())
        await posting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        answered.set()
        await cancelling
    assert [(c.code, c.ended_process) for c in pad.cells] == [("import time\ntime.sleep(999)", True)]


def test_a_cells_process_fields_come_before_the_fields_a_host_cuts():
    """A host that keeps a saved result cut short, as a stream that stores at
    most 65,536 characters of it does, still reads the fields before the
    cut. `json.dumps(asdict(cell))` writes them in the order `Cell` declares,
    so `stopped_at` and `ended_process` come before `description`,
    `estimated_time` and `logs`, the long fields such a cut falls in."""
    names = [f.name for f in fields(Cell)]
    assert max(names.index("stopped_at"), names.index("ended_process")) < min(
        names.index("description"), names.index("estimated_time"), names.index("logs"),
    )


# A traceback whose text names a line the cell never reached: the hint the
# boot puts before a ModuleNotFoundError carries the name the cell asked for.
_FORGED_LINE = (
    "'File \"<scratchpad>\", line 99, in <module>' is not installed, and imports never install anything.\n"
    'Traceback (most recent call last):\n  File "<scratchpad>", line 2, in <module>\nModuleNotFoundError: x\n'
)


@pytest.mark.parametrize("error, stopped_at, held", [
    ("KeyError: 'amount'", 5, False),
    ("FileNotFoundError: x", 2, True),
    ("KeyError: 'amount'", None, True),
    (_FORGED_LINE, 2, True),
    (None, 2, True),
], ids=["stopped-after-the-def", "stopped-before-the-def", "no-stop-line", "a-line-the-error-text-names",
        "a-stop-line-with-no-error-text"])
async def test_a_helper_a_failed_cell_defined_before_it_stopped_is_bound(project, error, stopped_at, held):
    """After a script ran, a call to a name no read code binds holds the
    cell. A cell that failed bound what it ran before the line the boot read
    from its traceback (`Cell.stopped_at`), so a later call to a helper it
    defined there runs with no card; one it defined past that line, or with
    no line to go by, may never have been bound. A line the error's text
    names, which the cell can shape, counts for nothing. A cell that gives
    the line it stopped at stopped there, whatever its error says."""
    pad = _runtime(
        project,
        "import subprocess, sys\nsubprocess.run([sys.executable, 'scripts/clean.py'], check=True)",
        "import pandas as pd\norders = pd.read_csv('stock.csv')\ndef summarize_orders(o):\n"
        "    return o.groupby('site').sum()\nprint(orders['amount'].sum())",
    )
    pad.cells[1].error = error
    pad.cells[1].stopped_at = stopped_at
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    outcome = await _hold()(session, pad=pad, code="print(summarize_orders(orders))")
    assert (outcome is not None) is held
    assert elicitor.asked == int(held)


def test_a_refused_cell_is_not_working_code_for_the_artifact_pipeline():
    refused = ToolOutcome(content="Not run", ok=True, reason="write_not_approved")
    assert _exec_ran(refused) is False


def test_every_cell_that_never_ran_says_so_first():
    """A host marks a step as not run by its result's opening "Not run: "."""
    from anton.core.utils.scratchpad import _refusal
    from anton.core.utils.write_check import CellWrites

    assert _refusal(CellWrites(unchecked=True), "cancelled").content.startswith("Not run: ")


# ── A script the step writes and runs ─────────────────────────────────────
#
# Asked to "write and run a script", agents save the script from a literal
# and run the file in the same step. A local pad runs the code the check hands
# it in place of the step's own, which runs the file only while it holds the
# text the check read, so a script that writes nothing needs no card.

_SAVE_SCRIPT = (
    "from pathlib import Path\nimport subprocess, sys\n"
    "script = '''{body}'''\n"
    "path = Path('job.py')\npath.write_text(script)\n"
)
_SAVED = _SAVE_SCRIPT + "subprocess.run([sys.executable, str(path)], check=True)\n"


async def test_a_local_pad_runs_a_saved_script_as_the_text_the_check_read_with_no_card(project):
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    pad = _runtime(project)
    code = _SAVED.format(body="print(sum(range(10)))")
    assert await _hold()(session, pad=pad, code=code) is None
    assert elicitor.asked == 0
    ran = pad.code_to_run(code)
    assert ran != code and "'-c', " in ran and "print(sum(range(10)))" in ran
    assert len(ran.splitlines()) == len(code.splitlines())
    # Handed over once: a later run of the same code runs as written.
    assert pad.code_to_run(code) == code


async def test_a_saved_script_keeps_its_card_on_a_pad_that_runs_the_step_as_written(project):
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    code = _SAVED.format(body="print(sum(range(10)))")
    outcome = await _hold()(session, pad=_Pad(), code=code)
    assert outcome is not None and outcome.reason == "write_not_approved"
    assert elicitor.asked == 1
    assert "This step can't be checked before it runs." in elicitor.prompts[0]


async def test_cancel_stops_a_saved_script_with_an_unresolved_import_before_the_pad_runs(project, monkeypatch):
    code = _SAVED.format(body="import importlib, os\nimportlib.import_module(os.environ['REPORT_MODULE'])")
    harness = _session(project, code)
    # The pad advertises checked execution and records calls without running Python.
    monkeypatch.setattr(harness.pad, "runs_checked_code", True, raising=False)
    seen = await _run(harness=harness, answers=[CANCEL])
    assert seen.ran_before == [0]
    assert "This step can't be checked before it runs." in seen.cards[0].request.prompt
    assert harness.pad.ran == []


@pytest.mark.parametrize("answer", [APPROVE, CANCEL], ids=["approve", "cancel"])
@pytest.mark.parametrize("run", [
    "subprocess.run([sys.executable, str(path)], check=True)",
    "import runpy\nrunpy.run_path(str(path))",
], ids=["subprocess", "runpy"])
async def test_a_delete_in_a_saved_script_waits_on_its_card_which_names_the_script(project, answer, run):
    (project / "notes.txt").write_text("x")
    elicitor = _AnswersAtOnce(answer=answer)
    session = await _gated_session(project, elicitor=elicitor)
    pad = _runtime(project)
    code = _SAVE_SCRIPT.format(body="import os\nos.remove('notes.txt')") + run + "\n"
    outcome = await _hold()(session, pad=pad, code=code)
    assert elicitor.asked == 1
    prompt = elicitor.prompts[0]
    assert "This step saves the script `job.py` and runs it." in prompt
    assert "This step would delete:\n\n```\nnotes.txt\n```" in prompt
    assert "It's this line in `job.py`:\n\n```\nos.remove('notes.txt')\n```" in prompt
    assert "can't be checked" not in prompt
    if answer == APPROVE:
        assert outcome is None
        assert pad.code_to_run(code) != code, "the approved step runs the text the card showed"
    else:
        assert outcome is not None and outcome.reason == "write_not_approved"


@pytest.mark.parametrize("body,lead", [
    (PUT_CELL, "This step would send PUT to:"),
    (UPDATE_CELL, "This step would change data in a connected source:"),
], ids=["request", "statement"])
async def test_a_request_or_a_statement_in_a_saved_script_waits_on_a_card_that_names_the_script(
    project, body, lead,
):
    """A saved script's request or SQL statement gets its own card, not the
    "can't be checked" one, with a line under it that names the script."""
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor)
    outcome = await _hold()(session, pad=_runtime(project), code=_SAVED.format(body=body))
    assert outcome is not None and outcome.reason == "write_not_approved"
    assert elicitor.asked == 1
    prompt = elicitor.prompts[0]
    assert "This step saves the script `job.py` and runs it." in prompt
    assert lead in prompt and "It's in `job.py`." in prompt
    assert "can't be checked" not in prompt


@pytest.mark.parametrize("beside", ["", "import os\nos.remove('notes.txt')\n"], ids=["post-alone", "post-and-a-delete"])
async def test_a_saved_script_s_post_to_a_relayed_host_adds_no_card_of_its_own(project, beside):
    """The write relay holds a POST to a host it relays and raises its own
    card for it, so a saved script's POST there adds none to the step's: a
    script that only posts runs with no card, as the text the check read,
    and one that also deletes waits on a card for the delete alone."""
    (project / "notes.txt").write_text("x")
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session = await _gated_session(project, elicitor=elicitor, http=RELAY_RULE, relay_hosts=RELAYED)
    pad = _runtime(project)
    code = _SAVED.format(body=RELAYED_POST + beside)
    outcome = await _hold()(session, pad=pad, code=code)
    if not beside:
        assert outcome is None and elicitor.asked == 0
        assert "'-c', " in pad.code_to_run(code)
        return
    assert outcome is not None and elicitor.asked == 1
    prompt = elicitor.prompts[0]
    assert "This step saves the script `job.py` and runs it." in prompt
    assert "This step would delete:\n\n```\nnotes.txt\n```" in prompt
    assert "would send" not in prompt and "can't be checked" not in prompt


async def test_a_saved_script_the_turn_runs_reaches_the_pad_as_the_checked_text(project):
    """Through a whole turn: no card, and the pad gets the step with its
    run of the file through `-c` and the prelude."""
    from anton.core.backends.base import ScratchpadRuntime

    class _SwappingPad(_Pad):
        runs_checked_code = True
        _pending_run = None
        expect_run = ScratchpadRuntime.expect_run
        code_to_run = ScratchpadRuntime.code_to_run

        async def execute_streaming(self, code: str, **kwargs: object):
            async for cell in super().execute_streaming(self.code_to_run(code), **kwargs):
                yield cell

    code = _SAVED.format(body="print('primes', [2, 3, 5, 7])")
    harness = _session(project, code)
    pad = _SwappingPad()
    harness.session._scratchpads.get_or_create = AsyncMock(return_value=pad)
    seen = await _run(harness=harness, answers=[])
    assert seen.cards == []
    assert len(pad.ran) == 1 and pad.ran[0] != code and "'-c', " in pad.ran[0]


# ── The page builder only reads ───────────────────────────────────────────
#
# The page builder's cells reach the gate through `handle_scratchpad` with
# its origin. Where a chat cell would get a card, a builder cell is refused
# with none, no wait, and no change to the turn's unanswered-card memory.
# Everything that lets a chat cell run with no card lets a builder cell run.

READ_ONLY = "write_refused_read_only"
READ_ONLY_NEXT = ("Continue from the data already gathered or available from the chat, and name any data you "
                  "couldn't get when you finish.")
# The builder's reset or removal of a scratchpad, refused whatever the setting.
PAD_REFUSED = ToolOutcome(
    content="Not run: the page builder doesn't reset or remove a scratchpad. It works in the chat's scratchpads, "
            "and that would clear the conversation's earlier cells or a scratchpad the chat uses. Keep working in "
            "the scratchpad as it is.",
    ok=True, reason=READ_ONLY,
)
REWRITE_FORBIDDEN = "Don't rewrite or retry this step another way"
READABLE_REREAD = "You may read the same data again in code that doesn't call into that earlier code."


def _exec(code: str, **extra: object) -> dict:
    return {"action": "exec", "name": "main", "code": code, "one_line_description": "step", **extra}


async def _builder_session(project: Path, *, elicitor: _AnswersAtOnce, pad: _Pad | None = None,
                           **settings: str) -> tuple[ChatSession, _Pad]:
    session = await _gated_session(project, elicitor=elicitor, **settings)
    pad = pad or _Pad()
    session._scratchpads.get_or_create = AsyncMock(return_value=pad)
    return session, pad


@pytest.mark.parametrize("code, http", [
    (UPDATE_CELL, ""),
    (RENAME_CELL, ""),
    (PLANNER_POST, PLANNER_RULE),
    (SCRIPT_CELL + EXEC_SCRIPT_CELL, ""),
    ("import requests\nrequests.delete('https://erp.example.com/api/suppliers/S005')\n", ""),
], ids=["sql", "held-file", "listed-post", "unread-code", "delete"])
async def test_builder_refused_read_only_without_card(project, caplog, code, http):
    from anton.core.tools.tool_handlers import handle_scratchpad
    from anton.core.utils.scratchpad import CELL_NOT_RUN_REASONS, WRITE_REFUSED_READ_ONLY, ReadOnlyRefusal

    elicitor = _AnswersAtOnce(answer=APPROVE)
    session, pad = await _builder_session(project, elicitor=elicitor, http=http)
    try:
        with caplog.at_level(logging.WARNING, logger=GATE_LOG):
            outcome = await handle_scratchpad(session, _exec(code), origin="page_builder")
        assert WRITE_REFUSED_READ_ONLY == READ_ONLY and READ_ONLY in CELL_NOT_RUN_REASONS
        assert isinstance(outcome, ReadOnlyRefusal) and (outcome.reason, outcome.ok) == (READ_ONLY, True)
        assert outcome.content.startswith("Not run: the page builder only reads data, and this step would ")
        assert f"this step would {outcome.change}, which needs the user's approval." in outcome.content
        assert "Nothing in this cell ran." in outcome.content and outcome.content.endswith(READ_ONLY_NEXT)
        assert "**Approve this change?**" not in outcome.content and "```" not in outcome.content
        assert elicitor.asked == 0, "no card and no wait"
        assert session._write_gate.unanswered is False, "a builder refusal leaves the chat's own cards alone"
        assert pad.ran == []
        assert [json.loads(line)["status"] for line in _decisions(caplog)] == ["refused_read_only"]
        assert _exec_ran(outcome) is False
    finally:
        await session.close()


async def test_a_chat_step_through_the_tool_handler_still_asks(project):
    from anton.core.tools.tool_handlers import handle_scratchpad

    elicitor = _AnswersAtOnce(answer=CANCEL)
    session, pad = await _builder_session(project, elicitor=elicitor)
    try:
        outcome = await handle_scratchpad(session, _exec(UPDATE_CELL))
        assert outcome.reason == "write_not_approved" and elicitor.asked == 1 and pad.ran == []
    finally:
        await session.close()


async def test_origin_cannot_be_set_through_the_tool_input(project):
    """The chat agent writes `tc_input`, so an `origin` there is ignored:
    the step is the chat's and its card asks."""
    from anton.core.tools.tool_handlers import handle_scratchpad
    from anton.core.utils.scratchpad import prepare_scratchpad_exec

    elicitor = _AnswersAtOnce(answer=CANCEL)
    session, pad = await _builder_session(project, elicitor=elicitor)
    try:
        through_handler = await handle_scratchpad(session, _exec(UPDATE_CELL, origin="page_builder"))
        prepared = await prepare_scratchpad_exec(session, _exec(UPDATE_CELL, origin="page_builder"))
        assert [through_handler.reason, prepared.reason] == ["write_not_approved"] * 2
        assert elicitor.asked == 2 and pad.ran == []
    finally:
        await session.close()


async def test_origin_cannot_be_set_through_the_tool_input_in_a_turn(project):
    """The same on the chat's own streaming exec path, which every host runs."""
    harness = _session(project)
    plan_stream = harness.session._llm.plan_stream
    sent = False

    def with_origin(**kwargs):
        nonlocal sent
        if not sent:
            sent = True
            response = LLMResponse(
                content="Working.", tool_calls=[ToolCall(id="tc_1", name="scratchpad",
                                                         input=_exec(UPDATE_CELL, origin="page_builder"))],
                usage=Usage(input_tokens=10, output_tokens=20), stop_reason="tool_use",
            )

            async def gen():
                yield StreamComplete(response=response)

            return gen()
        return plan_stream(**kwargs)

    harness.session._llm.plan_stream = with_origin
    seen = await _run(harness=harness, answers=[CANCEL])
    assert len(seen.cards) == 1 and harness.pad.ran == []


# The cards the base anton showed for these steps, byte for byte. A chat
# cell's card must not change.
CHAT_CARDS = {
    "update": (
        UPDATE_CELL, (),
        "**Approve this change?**\n\nThis step would change data in a connected source:\n\n```\nUPDATE suppliers\n"
        "SET lead_time_days = %s\nWHERE supplier_id = %s\nwith values (21, 'S005')\n```\n\n"
        "It runs only if you approve. Cancel, Skip or no answer stops it.",
    ),
    "put": (
        PUT_CELL, (),
        "**Approve this change?**\n\nThis step would send PUT to:\n\n```\nhttps://erp.example.com/api/suppliers/S005\n"
        "```\n\n```\nr = requests.put('https://erp.example.com/api/suppliers/S005', json={'lead_time_days': 21})\n"
        "```\n\nIt runs only if you approve. Cancel, Skip or no answer stops it.",
    ),
    "unread": (
        EXEC_SCRIPT_CELL, (SCRIPT_CELL,),
        "**Approve this change?**\n\nThis step can't be checked before it runs.\n\nIt runs code the check can't "
        "read:\n\n```\nexec(compile(SCRIPT, \"job\", \"exec\"))\n```\n\nThe step's code:\n\n```\n"
        "exec(compile(SCRIPT, \"job\", \"exec\"))\n\n```\n\nIt runs only if you approve. Cancel, Skip or no answer "
        "stops it.",
    ),
}


@pytest.mark.parametrize("name", list(CHAT_CARDS))
async def test_a_chat_cells_card_is_byte_identical_to_the_base(project, name):
    from anton.core.tools.tool_handlers import handle_scratchpad
    from anton.core.utils.scratchpad import _card_prompt
    from anton.core.utils.write_check import EarlierCell, find_cell_writes

    code, earlier, card = CHAT_CARDS[name]
    writes = find_cell_writes(code=code, earlier=tuple(EarlierCell(code=c) for c in earlier), snapshots=())
    assert _card_prompt(writes, code) == card
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session, _ = await _builder_session(project, elicitor=elicitor, pad=_pad_after(*earlier))
    try:
        await handle_scratchpad(session, _exec(code))
        await _hold()(session, pad=_pad_after(*earlier), code=code, origin="chat")
    finally:
        await session.close()
    assert elicitor.prompts == [card, card]


@pytest.mark.parametrize("code", [
    "print(1)\n",
    "import pandas as pd\npd.read_csv('stock.csv').to_csv('stock.csv', mode='a', header=False)\n",
    "open('summary.md', 'w').write('One line.')\n",
    "import requests\nprint(requests.get('https://erp.example.com/api/suppliers').json())\n",
], ids=["read", "append", "new-file", "get"])
async def test_a_builder_step_that_needs_no_card_still_runs(project, code):
    from anton.core.tools.tool_handlers import handle_scratchpad

    elicitor = _AnswersAtOnce(answer=CANCEL)
    session, pad = await _builder_session(project, elicitor=elicitor)
    try:
        outcome = await handle_scratchpad(session, _exec(code), origin="page_builder")
    finally:
        await session.close()
    assert outcome.reason != READ_ONLY and pad.ran == [code] and elicitor.asked == 0


async def test_a_builder_step_a_waiver_lets_run_with_no_card_still_runs(project, caplog):
    """`write_approval_unchecked` and the write relay let a chat cell run
    with no card, and they let the builder's run the same way. So does a
    session with no gate at all."""
    elicitor = _AnswersAtOnce(answer=CANCEL)
    session, _ = await _builder_session(project, elicitor=elicitor, http=RELAY_RULE, relay_hosts=RELAYED)
    session._write_gate.unchecked = "own"
    try:
        with caplog.at_level(logging.WARNING, logger=GATE_LOG):
            unread = await _hold()(session, pad=_pad_after(SCRIPT_CELL, EXEC_SCRIPT_CELL), code=CALL_SCRIPT_CELL,
                                   origin="page_builder")
            relayed = await _hold()(session, pad=_Pad(), code=RELAYED_POST, origin="page_builder")
    finally:
        await session.close()
    assert (unread, relayed, elicitor.asked) == (None, None, 0)
    assert [json.loads(line) for line in _decisions(caplog)] == [
        {"kinds": [], "count": 0, "status": "not_held_unchecked", "origin": "page_builder", "mode": "own",
         "causes": ["uses"]},
    ]
    harness = _session(project, write_approval=False)
    try:
        assert await _hold()(harness.session, pad=_Pad(), code=UPDATE_CELL, origin="page_builder") is None
    finally:
        await harness.session.close()


@pytest.mark.parametrize("action", ["reset", "remove"])
async def test_the_builder_resets_and_removes_no_scratchpad(project, action):
    """A reset or a removal would clear the conversation's cells or a pad
    the chat uses, so the builder may do neither. View, dump and install
    still work, and the chat's own reset and removal still go through."""
    from anton.core.tools.tool_handlers import handle_scratchpad

    session = await _gated_session(project)
    pad = MagicMock(reset=AsyncMock(), close=AsyncMock(), view=MagicMock(return_value="cells"),
                    render_notebook=MagicMock(return_value="notebook"),
                    install_packages=AsyncMock(return_value="Installed polars."))
    session._scratchpads.pads["main"] = pad
    session._scratchpads.get_or_create = AsyncMock(return_value=pad)
    session._scratchpads.remove = AsyncMock(return_value="removed")
    try:
        outcome = await handle_scratchpad(session, {"action": action, "name": "main"}, origin="page_builder")
        assert outcome == PAD_REFUSED
        pad.reset.assert_not_awaited()
        session._scratchpads.remove.assert_not_awaited()
        for shown, text in (("view", "cells"), ("dump", "notebook")):
            seen = await handle_scratchpad(session, {"action": shown, "name": "main"}, origin="page_builder")
            assert seen.content == text
        with patch("anton.analytics.send_event"):
            installed = await handle_scratchpad(session, {"action": "install", "name": "main", "packages": ["polars"]},
                                                origin="page_builder")
        assert installed == "Installed polars."
        pad.install_packages.assert_awaited_once_with(["polars"])
        chat = await handle_scratchpad(session, {"action": action, "name": "main"})
        assert chat in ("Scratchpad 'main' reset. All state cleared.", "removed")
    finally:
        await session.close()


@pytest.mark.parametrize("action", ["reset", "remove"])
async def test_the_builder_resets_and_removes_no_scratchpad_with_write_approval_off(project, caplog, action):
    """The builder works in the chat's scratchpads on every host, so the
    refusal holds with no write gate on the session too, and it writes the
    decision line a refused builder cell writes. The chat's own reset and
    removal still go through."""
    from anton.core.tools.tool_handlers import handle_scratchpad

    harness = _session(project, write_approval=False)
    session = harness.session
    pad = MagicMock(reset=AsyncMock(), close=AsyncMock())
    session._scratchpads.pads["main"] = pad
    session._scratchpads.remove = AsyncMock(return_value="removed")
    try:
        assert session._write_gate is None
        with caplog.at_level(logging.WARNING, logger=GATE_LOG):
            outcome = await handle_scratchpad(session, {"action": action, "name": "main"}, origin="page_builder")
        assert outcome == PAD_REFUSED
        pad.reset.assert_not_awaited()
        session._scratchpads.remove.assert_not_awaited()
        records = [r for r in caplog.records if r.name == GATE_LOG and r.levelno == logging.WARNING]
        assert [r.msg for r in records] == ["write approval: %s"]
        assert json.loads(records[0].args[0]) == {
            "kinds": [action], "count": 1, "status": "refused_read_only", "origin": "page_builder",
        }
        chat = await handle_scratchpad(session, {"action": action, "name": "main"})
        assert chat in ("Scratchpad 'main' reset. All state cleared.", "removed")
    finally:
        await session.close()


async def test_a_hold_carried_over_from_an_earlier_step_invites_a_readable_read(project):
    """The builder's call uses only what code an earlier step ran may have
    set: it may read the same data again in code that doesn't call into
    that code, so the refusal says so instead of forbidding a rewrite."""
    elicitor = _AnswersAtOnce(answer=APPROVE)
    session = await _gated_session(project, elicitor=elicitor)
    try:
        outcome = await _hold()(session, pad=_pad_after(SCRIPT_CELL, EXEC_SCRIPT_CELL), code=CALL_SCRIPT_CELL,
                                origin="page_builder")
    finally:
        await session.close()
    assert outcome.content == (
        "Not run: the page builder only reads data, and this step would run code the check couldn't read, which "
        "needs the user's approval. Nothing in this cell ran. The check held it only because it uses what code "
        "an earlier step ran may have set (`job_main`), and the check couldn't read that code. " + READABLE_REREAD
        + " " + READ_ONLY_NEXT
    )
    assert REWRITE_FORBIDDEN not in outcome.content and elicitor.asked == 0


@pytest.mark.parametrize("earlier, code", [
    ((), UPDATE_CELL),
    ((SCRIPT_CELL,), EXEC_SCRIPT_CELL),
    ((SCRIPT_CELL, EXEC_SCRIPT_CELL), UPDATE_CELL + CALL_SCRIPT_CELL),
    ((), RENAME_CELL),
], ids=["sql", "runs-unread-code", "uses-beside-an-update", "held-file"])
async def test_any_other_hold_forbids_a_rewrite(project, earlier, code):
    elicitor = _AnswersAtOnce(answer=APPROVE)
    session = await _gated_session(project, elicitor=elicitor)
    try:
        outcome = await _hold()(session, pad=_pad_after(*earlier), code=code, origin="page_builder")
    finally:
        await session.close()
    assert outcome.reason == READ_ONLY and elicitor.asked == 0
    assert (REWRITE_FORBIDDEN + ": don't build the statement, path or URL at run time, and don't use another "
            "tool for it. " + READ_ONLY_NEXT) in outcome.content
    assert READABLE_REREAD not in outcome.content


async def test_a_builder_refusal_after_a_chat_timeout_is_still_the_read_only_refusal(project):
    """A chat card timed out earlier in the turn, so later chat cells are
    refused without a card. A builder cell is refused for its own reason,
    and it leaves that memory as it was."""
    elicitor = _AnswersAtOnce(answer=TIMEOUT)
    session = await _gated_session(project, elicitor=elicitor)
    try:
        chat = await _hold()(session, pad=_Pad(), code=UPDATE_CELL)
        assert "no one answered in time" in chat.content and session._write_gate.unanswered is True
        builder = await _hold()(session, pad=_Pad(), code=RENAME_CELL, origin="page_builder")
        assert builder.reason == READ_ONLY
        assert builder.content.startswith("Not run: the page builder only reads data, and this step would rename")
        assert "unanswered" not in builder.content
        assert session._write_gate.unanswered is True and elicitor.asked == 1
        later_chat = await _hold()(session, pad=_Pad(), code=UPDATE_CELL)
        assert "an earlier approval request in this turn went unanswered" in later_chat.content
        assert elicitor.asked == 1
    finally:
        await session.close()


async def test_each_decision_logs_its_origin_and_a_builder_refusal_logs_refused_read_only(project, caplog):
    """Through the real call site: the chat's card and the builder's
    refusal each write the decision line, with whose step it was."""
    from anton.core.tools.tool_handlers import handle_scratchpad

    session, _ = await _builder_session(project, elicitor=_AnswersAtOnce(answer=CANCEL))
    try:
        with caplog.at_level(logging.WARNING, logger=GATE_LOG):
            await handle_scratchpad(session, _exec(UPDATE_CELL))
            await handle_scratchpad(session, _exec(UPDATE_CELL), origin="page_builder")
    finally:
        await session.close()
    records = [r for r in caplog.records if r.name == GATE_LOG and r.levelno == logging.WARNING]
    assert [r.msg for r in records] == ["write approval: %s"] * 2
    assert [json.loads(r.args[0]) for r in records] == [
        {"kinds": ["sql"], "count": 1, "status": "cancelled", "origin": "chat"},
        {"kinds": ["sql"], "count": 1, "status": "refused_read_only", "origin": "page_builder"},
    ]
    assert "suppliers" not in caplog.text, "the log line holds kinds and counts, never the statement"


def test_the_read_only_refusal_maps_like_a_refused_write():
    from anton.core.root_cause import _SENTINEL_REASONS, TIER_SELF

    assert _SENTINEL_REASONS[READ_ONLY] == _SENTINEL_REASONS["write_not_approved"] == (TIER_SELF, "invalid_argument")


@pytest.mark.parametrize(("scope", "native"), [("outside", {"web_search"}), ("all", {"web_search", "web_fetch"})])
def test_outside_scope_routes_web_fetch_through_the_handler_that_asks(tmp_path, scope, native):
    """A provider-run fetch opens an acting address with no card, so under "outside" web_fetch isn't native."""
    harness = _session(tmp_path, scope=scope)
    llm = harness.session._llm
    llm.planning_provider.native_web_tools = MagicMock(return_value={"web_search", "web_fetch"})
    fresh = ChatSession(ChatSessionConfig(
        llm_client=llm, workspace=harness.session._workspace,
        settings=CoreSettings(write_approval=True, write_approval_scope=scope),
    ))
    assert fresh._native_web_tools == native
    assert ("web_fetch" in fresh._fallback_web_tools) == (scope == "outside")


@pytest.mark.parametrize(("scope", "opens", "native"), [
    ("outside", True, set()),
    ("outside", False, {"web_search"}),
    ("all", True, {"web_search", "web_fetch"}),
])
def test_outside_scope_drops_a_provider_search_that_also_opens_pages(tmp_path, scope, opens, native):
    """OpenAI's one search tool covers fetch, so under "outside" search goes through the handler too."""
    harness = _session(tmp_path, scope=scope)
    llm = harness.session._llm
    llm.planning_provider.native_web_tools = MagicMock(return_value={"web_search", "web_fetch"})
    llm.planning_provider.native_search_opens_pages = MagicMock(return_value=opens)
    fresh = ChatSession(ChatSessionConfig(
        llm_client=llm, workspace=harness.session._workspace,
        settings=CoreSettings(write_approval=True, write_approval_scope=scope),
    ))
    assert fresh._native_web_tools == native


def test_only_direct_openai_search_opens_pages():
    from anton.core.llm.openai import OpenAIProvider

    def flavor(name):
        provider = OpenAIProvider.__new__(OpenAIProvider)
        provider._flavor = name
        return provider.native_search_opens_pages()

    assert flavor(OpenAIProvider.FLAVOR_OPENAI) is True
    assert flavor(OpenAIProvider.FLAVOR_MINDS_PASSTHROUGH) is False
