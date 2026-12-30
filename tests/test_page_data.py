"""The data an html-app page shows comes from the file gathering saved, never
from rows a model copied: gathering is sent back once to save it, both page
builders bind it, and a page that ignores it is sent back once."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from anton.core.llm.provider import LLMResponse, StreamComplete, ToolCall, Usage
from anton.core.tools.generate_artifact import (
    component_page, engine, fast_static, observed_data, orchestrator, page_data, prompts, static_gathering,
)
from anton.core.tools.generate_artifact.discovery import checkpoint as cp
from anton.core.tools.generate_artifact.discovery import engine as discovery
from anton.core.tools.generate_artifact.discovery import prompts as discovery_prompts
from anton.core.tools.generate_artifact.discovery.brief import redraw_brief
from anton.core.tools.generate_artifact.discovery.notes import web_verified_sources
from anton.core.tools.generate_artifact.state import (
    BrowserCheck, BrowserCheckFailed, FetchVerdict, GenState, RequiredData, RequiredDataItem, SkippedStep, VerifyResult,
)
from anton.core.tools.generate_artifact.verifiers import verify_reads_page_data
from anton.core.tools.registry import ToolOutcome
from tests.streaming_llm import StreamingLLM

ROWS = {"orders": [{"Id": f"CO-{i}", "Value": i} for i in range(20)]}
POINTER = "All 169 order lines are in scratchpad `main`, variable `frames`."
READS = "<script>const rows = Object.values(window.ARTIFACT_DATA)[0].orders;</script>"
MAKES_UP = "<script>const rows = Array.from({length: 20}, (_, i) => ({Value: i}));</script>"


def _page(script: str) -> str:
    return ('<!doctype html><html lang="en"><head><meta name="viewport" content="width=device-width"></head>'
            f'<body><div id="a"></div>{script}</body></html>')


def _save(folder: Path, data=ROWS) -> None:
    (folder / "observed-data.json").write_text(json.dumps(data))


def _bound(folder: Path) -> list:
    return list(observed_data.previous_data((folder / "index.html").read_text()).values())


def _state(folder: Path, session=None, **over) -> GenState:
    session = session or SimpleNamespace(history=[], question_count=0, elicitor=None, emit=AsyncMock())
    base = dict(session=session, artifact_type="html-app", artifact_path=folder, slug="kpi",
                user_request="KPI page for late orders", agent_understanding="A KPI page")
    return GenState(**{**base, **over})


def _call(tool: str, **inp) -> LLMResponse:
    return LLMResponse(content="", usage=Usage(input_tokens=1, output_tokens=1),
                       tool_calls=[ToolCall(id=tool, name=tool, input=inp)])


def _exec() -> LLMResponse:
    return _call("scratchpad", action="exec", name="main", code="load()", one_line_description="Load")


def _finish(*, mark: str = "", artifact_type: str = "html-app", sources=("orders",)) -> LLMResponse:
    findings = [{"source": "orders", "verified_by": mark}] if mark else []
    return _call("finish_gathering", artifact_type=artifact_type, summary="orders", data_sources=list(sources),
                 data_findings=findings)


def _continued(folder: Path, *, entry: str = cp.ENTRY_CONFIRM, **over) -> GenState:
    """The next call of the run whose checkpoint is in `folder`."""
    known_data = over.pop("known_data", "")
    state = _state(folder, known_data=known_data, handoff_before=static_gathering.fingerprint(folder), entry=entry)
    engine._restore(state, cp.load(folder), entry=entry)
    for name, value in over.items():
        setattr(state, name, value)
    return state


async def _gather(state: GenState, monkeypatch, *rounds, cells=(), run=discovery.run_gathering_loop) -> list[str]:
    """Run gathering over scripted rounds; `cells` are what each scratchpad
    call does to the folder. Returns the text of every tool result."""
    cells = iter(cells)

    async def scratchpad(session, inp, *, origin):
        if (save := next(cells, None)) is not None:
            save(state.artifact_path)
        return ToolOutcome("169 rows", ok=True)

    monkeypatch.setattr("anton.core.tools.tool_handlers.handle_scratchpad", scratchpad)
    steps = iter(rounds)
    model = AsyncMock(side_effect=lambda **kwargs: next(steps))
    state.session._llm = StreamingLLM(plan=model, code=model)
    await run(state)
    assert next(steps, None) is None, "a scripted round was not used"
    return [str(block["content"]) for message in state.messages if isinstance(message["content"], list)
            for block in message["content"] if block.get("type") == "tool_result"]


# ── Gathering saves the data ─────────────────────────────────────────────────

async def test_data_a_cell_read_is_sent_back_once_to_be_saved(tmp_path, monkeypatch):
    state = _state(tmp_path)
    results = await _gather(state, monkeypatch, _exec(), _finish(), _exec(), _finish(), cells=[None, _save])
    assert str(tmp_path / "observed-data.json") in results[1] and "orders" in results[1]
    assert results[-1] == "ok"
    assert state.gathering_complete and state.unsaved_sources == []


async def test_saved_data_finishes_at_once(tmp_path, monkeypatch):
    state = _state(tmp_path)
    assert (await _gather(state, monkeypatch, _exec(), _finish(), cells=[_save]))[-1] == "ok"
    assert state.gathering_complete


async def test_the_second_finish_stands_and_the_result_warns(tmp_path, monkeypatch):
    state = _state(tmp_path)
    await _gather(state, monkeypatch, _exec(), _finish(), _finish())
    assert state.gathering_complete and state.unsaved_sources == ["orders"]
    assert page_data.collect(state, "").data == {}
    assert state.verify_warnings == [page_data.NOT_SAVED_WARNING + "orders"]


@pytest.mark.parametrize("body", ["not JSON", '{"access_token": "do-not-embed"}'])
async def test_a_file_the_page_cannot_use_is_not_saved_data(tmp_path, monkeypatch, body):
    def broken(folder):
        (folder / "observed-data.json").write_text(body)

    state = _state(tmp_path)
    await _gather(state, monkeypatch, _exec(), _finish(), _exec(), _finish(), cells=[broken, _save])
    assert state.unsaved_sources == []


async def test_the_model_is_told_why_its_file_cannot_be_used(tmp_path, monkeypatch):
    def not_a_number(folder):
        (folder / "observed-data.json").write_text('{"orders": [NaN]}')

    results = await _gather(_state(tmp_path), monkeypatch, _exec(), _finish(), _finish(), cells=[not_a_number])
    assert "NaN" in results[1]


async def test_cells_that_ran_for_no_named_source_are_asked_about_once(tmp_path, monkeypatch):
    """The model may forget to name its source. Naming none twice says the
    page shows nothing the cells read, which needs no warning."""
    state = _state(tmp_path)
    results = await _gather(state, monkeypatch, _exec(), _finish(sources=()), _finish(sources=()))
    assert "Not finished" in results[1]
    assert state.gathering_complete and state.unsaved_sources == []


async def test_known_data_that_names_a_scratchpad_is_not_the_data(tmp_path, monkeypatch):
    state = _state(tmp_path, known_data=POINTER)
    results = await _gather(
        state, monkeypatch, _finish(mark="known_data"), _exec(), _finish(), cells=[_save])
    assert "Not finished" in results[0]
    assert state.gathering_complete and state.known_data_verified == []


@pytest.mark.parametrize("known_data", ["site,qty\nToronto,4", "Battery cell 4: 3.2 V", "Tower cells 12 and 13 are down"])
async def test_values_pasted_in_known_data_need_no_file(tmp_path, monkeypatch, known_data):
    state = _state(tmp_path, known_data=known_data)
    await _gather(state, monkeypatch, _finish(mark="known_data"))
    assert state.gathering_complete and state.unsaved_sources == []


_TABLE = "Id,Value\nCO-1,5\nCO-2,6"


@pytest.mark.parametrize("known_data", [
    POINTER,
    "The rows are in the scratchpads main and aux.",
    "See scratchpad_main, variable frames",
    "169 rows (cell 3 of `main`)",
    "See `main`, variable `frames`",
    "The rows are in pad main",
    f"First rows, from scratchpad `main`:\n{_TABLE}",
], ids=["pointer", "plural", "joined", "cell", "variable", "pad", "first-rows"])
async def test_known_data_that_names_a_scratchpad_is_asked_for_once_and_then_reported(tmp_path, monkeypatch, known_data):
    """The first rows of a table look like all of it, so no text beside a scratchpad's name counts as the data."""
    state = _state(tmp_path, known_data=known_data)
    results = await _gather(state, monkeypatch, _finish(mark="known_data"), _finish(mark="known_data"))
    assert "Not finished" in results[0]
    assert state.gathering_complete and state.unsaved_sources == ["orders"]


@pytest.mark.parametrize("known_data, asked", [(_TABLE, False), (POINTER, True)], ids=["rows", "pointer"])
async def test_rows_passed_later_settle_a_source_that_was_never_saved(tmp_path, monkeypatch, known_data, asked):
    first = _state(tmp_path, declared_sources=["orders"], unsaved_sources=["orders"], gathering_complete=True)
    orchestrator._save_checkpoint(first, cp.STAGE_AWAITING_CONFIRMATION)
    state = _continued(tmp_path, known_data=known_data)
    results = await _gather(state, monkeypatch, *[_finish(mark="known_data")] * (2 if asked else 1))
    assert any("Not finished" in r for r in results) is asked
    assert state.unsaved_sources == (["orders"] if asked else [])


@pytest.mark.parametrize("again", [POINTER, POINTER + " Reloaded: now `orders_v2`."], ids=["same", "other"])
async def test_a_pointer_to_reloaded_rows_is_asked_for(tmp_path, monkeypatch, again):
    """The file an earlier call saved goes with the text that call had."""
    _save(tmp_path)
    first = _state(tmp_path, known_data=POINTER, declared_sources=["orders"], gathering_complete=True)
    orchestrator._save_checkpoint(first, cp.STAGE_AWAITING_CONFIRMATION)
    fresh = {"orders": [{"Id": "NEW"}] * 20}
    rounds = [_finish()] if again == POINTER else [_finish(), _exec(), _finish()]
    state = _continued(tmp_path, known_data=again)
    await _gather(state, monkeypatch, *rounds, cells=[lambda folder: _save(folder, fresh)])
    assert list(page_data.collect(state, "").data.values()) == [ROWS if again == POINTER else fresh]


async def test_one_cell_that_saves_and_completes_settles_every_source(tmp_path, monkeypatch):
    state = _state(tmp_path, unsaved_sources=["orders"], act_first=True)
    call = _call("scratchpad", action="exec", name="main", code="save()", one_line_description="Save",
                 complete_static_artifact={"summary": "orders", "data_sources": ["orders"]})
    await _gather(state, monkeypatch, call, cells=[_save])
    assert state.gathering_complete and state.unsaved_sources == []


async def test_a_source_the_page_does_not_show_can_be_left_out(tmp_path, monkeypatch):
    """A cell may only look at the page. The way out the request offers gives no warning."""
    state = _state(tmp_path)
    results = await _gather(state, monkeypatch, _exec(), _finish(), _finish(sources=()))
    assert "finish without that source" in results[1]
    assert state.gathering_complete and state.unsaved_sources == []


async def test_a_deleted_credential_file_is_explained(tmp_path, monkeypatch):
    def with_token(folder):
        (folder / "observed-data.json").write_text('{"access_token": "do-not-embed"}')

    results = await _gather(_state(tmp_path), monkeypatch, _exec(), _finish(), _finish(), cells=[with_token])
    assert "contains credentials" in results[1]


@pytest.mark.parametrize("rounds, unsaved", [
    ([_exec(), _finish(sources=("orders", "returns")), _finish(sources=("orders", "returns"))], ["orders", "returns"]),
    ([_finish()], []),
], ids=["reads-more", "only-talks"])
async def test_a_second_gathering_is_judged_by_its_own_cells(tmp_path, monkeypatch, rounds, unsaved):
    """The user may send the brief back for more data after the first file was saved."""
    state = _state(tmp_path)
    await _gather(state, monkeypatch, _exec(), _finish(), cells=[_save])
    results = await _gather(state, monkeypatch, *rounds)
    assert any("Not finished" in r for r in results) is bool(unsaved)
    assert state.unsaved_sources == unsaved


async def test_a_second_gathering_without_cells_keeps_what_the_first_left_unsaved(tmp_path, monkeypatch):
    state = _state(tmp_path)
    await _gather(state, monkeypatch, _exec(), _finish(), _finish())
    await _gather(state, monkeypatch, _finish())
    assert state.unsaved_sources == ["orders"]


async def test_a_gathering_that_ends_without_a_finish_is_recorded_for_the_next_call(tmp_path, monkeypatch):
    text = LLMResponse(content="I read 169 orders.", usage=Usage(input_tokens=1, output_tokens=1))
    first = _state(tmp_path)
    await _gather(first, monkeypatch, _exec(), text)
    orchestrator._save_checkpoint(first, cp.STAGE_AWAITING_CONFIRMATION)
    again = _state(tmp_path)
    engine._restore(again, cp.load(tmp_path), entry=cp.ENTRY_CONFIRM)
    page_data.collect(again, "")
    assert again.verify_warnings == [page_data.NOT_SAVED_WARNING + page_data.UNNAMED_SOURCE]


async def test_only_an_html_app_needs_the_file(tmp_path, monkeypatch):
    state = _state(tmp_path, artifact_type="fullstack-stateless-app", known_data=POINTER)
    await _gather(state, monkeypatch, _exec(), _finish(artifact_type="fullstack-stateless-app"))
    assert state.gathering_complete and state.unsaved_sources == []


@pytest.mark.parametrize("refused_now", [True, False], ids=["now", "in-the-last-call"])
async def test_only_a_cell_refused_in_this_gathering_is_not_asked_for_again(tmp_path, monkeypatch, refused_now):
    skipped = SkippedStep(description="Save the orders", change="write")
    state = _state(tmp_path, skipped_steps=[] if refused_now else [skipped])
    cell = (lambda folder: state.skipped_steps.append(skipped)) if refused_now else None
    rounds = [_exec(), _finish()] if refused_now else [_exec(), _finish(), _exec(), _finish()]
    results = await _gather(state, monkeypatch, *rounds, cells=[cell] if refused_now else [None, _save])
    assert any("Not finished" in r for r in results) is not refused_now
    assert state.gathering_complete and state.unsaved_sources == (["orders"] if refused_now else [])


async def test_the_last_round_finishes_without_the_file(tmp_path, monkeypatch):
    monkeypatch.setattr(discovery, "MAX_ROUNDS", 2)
    state = _state(tmp_path)
    await _gather(state, monkeypatch, _exec(), _finish())
    assert state.gathering_complete and state.unsaved_sources == ["orders"]


def test_a_source_read_from_the_web_needs_no_file(tmp_path):
    finish = _finish(mark="https://example.com/orders").tool_calls[0].input
    state = _state(tmp_path, web_calls=[{"kind": "web_fetch"}])
    state.declared_sources = ["orders"]
    assert web_verified_sources(finish) == {"orders"}
    assert page_data.unsaved_sources(state, finish, ran=True) == []
    state.web_calls = []
    assert page_data.unsaved_sources(state, finish, ran=True) == ["orders"]
    called = _finish(mark="https://api.example.com/orders, scratchpad main cell 2").tool_calls[0].input
    assert web_verified_sources(called) == set()


# ── The page reads the data ──────────────────────────────────────────────────

@pytest.mark.parametrize("script, retry, tier", [
    (READS, True, None), (MAKES_UP, True, "errors"), (MAKES_UP, False, "warnings"),
], ids=["reads", "ignores", "ignores-again"])
def test_a_page_that_ignores_its_data_is_an_error_and_then_a_warning(script, retry, tier):
    verdict = verify_reads_page_data(observed_data.bind(_page(script), {"k": ROWS}), retry=retry)
    assert (bool(verdict.errors), bool(verdict.warnings)) == (tier == "errors", tier == "warnings")


@pytest.mark.parametrize("data, must_read", [
    (ROWS, True),
    ({"orders": {f"CO-{i}": {"Value": i, "Status": "open", "Site": f"S{i}"} for i in range(169)}}, True),
    ({"total": 42, "months": ["Jan", "Feb", "Mar"]}, False),
    ({"total": 42}, False),
], ids=["rows", "keyed-rows", "short-list", "figures"])
def test_the_data_must_be_read_only_when_the_writer_saw_a_part_of_it(tmp_path, data, must_read):
    _save(tmp_path, data)
    assert page_data.collect(_state(tmp_path), "").must_be_read is must_read
    assert not page_data.PageData().must_be_read


@pytest.mark.parametrize("second, warned", [(READS, False), (MAKES_UP, True)], ids=["fixed", "ignored-again"])
async def test_the_direct_writer_repairs_a_page_that_ignores_its_data(tmp_path, monkeypatch, second, warned):
    _save(tmp_path)
    replies = iter([component_page.FALLBACK, _page(MAKES_UP), _page(second)])
    sent = []

    async def stream(**kwargs):
        sent.append(kwargs["messages"][-1]["content"])
        yield StreamComplete(LLMResponse(content=next(replies)))

    monkeypatch.setattr(fast_static.verifiers, "verify_frontend_live", lambda *a, **kw: BrowserCheck(status="passed"))
    state = _state(tmp_path, SimpleNamespace(_llm=SimpleNamespace(code_stream=stream), history=[]), act_first=True)
    assert (await fast_static.run(state))["status"] == "generated"
    assert "never reads window.ARTIFACT_DATA" in sent[2]
    assert _bound(tmp_path) == [ROWS]
    assert any("figures were written by the model" in w for w in state.verify_warnings) is warned


# ── The normal pipeline binds the same file ──────────────────────────────────

def _pipeline(state: GenState, monkeypatch, *scripts) -> list[str]:
    """Stub the write loop and the browser; returns the kickoffs it receives."""
    pages, kickoffs = iter(scripts), []

    async def loop(**kwargs):
        kickoffs.append(str(kwargs["kickoff"]))
        (state.artifact_path / "index.html").write_text(_page(next(pages)))
        return {"files_written": ["index.html"], "rounds_used": 1, "summary": "s"}

    monkeypatch.setattr(orchestrator.engine, "_run_loop", loop)
    monkeypatch.setattr(orchestrator.verifiers, "verify_frontend_live", lambda *a, **kw: BrowserCheck(status="passed"))
    return kickoffs


def _pipeline_session(**settings) -> AsyncMock:
    session = AsyncMock()
    session._scratchpads.cell_sandbox = None
    session._scratchpads.seatbelt_sandbox = None
    session._settings = SimpleNamespace(**settings)
    return session


async def test_the_normal_pipeline_puts_the_saved_data_into_the_page(tmp_path, monkeypatch):
    _save(tmp_path)
    state = _state(tmp_path, _pipeline_session())
    kickoffs = _pipeline(state, monkeypatch, READS)
    assert await orchestrator._gen_verify_frontend(state) is None
    assert _bound(tmp_path) == [ROWS]
    assert "## Page data" in kickoffs[0] and '["orders"]' in kickoffs[0] and "CO-19" not in kickoffs[0]
    assert state.internal_files == ["observed-data.json"]


async def test_the_normal_pipeline_repairs_a_page_that_ignores_its_data(tmp_path, monkeypatch):
    _save(tmp_path)
    state = _state(tmp_path, _pipeline_session())
    kickoffs = _pipeline(state, monkeypatch, MAKES_UP, MAKES_UP)
    assert await orchestrator._gen_verify_frontend(state) is None
    assert "never reads window.ARTIFACT_DATA" in kickoffs[1]
    assert any("figures were written by the model" in w for w in state.verify_warnings)


async def test_the_normal_pipeline_writes_the_data_as_files_with_multi_file_artifacts(tmp_path, monkeypatch):
    _save(tmp_path)
    state = _state(tmp_path, _pipeline_session(multi_file_artifacts=True))
    _pipeline(state, monkeypatch, READS)
    assert await orchestrator._gen_verify_frontend(state) is None
    page = (tmp_path / "index.html").read_text()
    assert observed_data.bound_data_file(page) == "data/observed.json" and "CO-19" not in page
    assert list(json.loads((tmp_path / "data/observed.json").read_text()).values()) == [ROWS]
    assert {"data/observed.json", "data/observed.js"} <= set(state.files_written)


async def test_an_edit_keeps_the_data_the_page_already_binds(tmp_path, monkeypatch):
    """No new hand-off: the generator overwrites the page, so its data is
    read back before that. The file an earlier build left is not used."""
    kept = {"orders": [{"Id": "KEPT"}] * 3}
    (tmp_path / "index.html").write_text(observed_data.bind(_page(READS), {observed_data.identity(kept): kept}))
    _save(tmp_path)
    state = _state(tmp_path, _pipeline_session(), handoff_before=static_gathering.fingerprint(tmp_path))
    _pipeline(state, monkeypatch, READS)
    assert await orchestrator._gen_verify_frontend(state) is None
    assert _bound(tmp_path) == [kept]


async def _build(folder: Path, monkeypatch, builder: str, *scripts, **over) -> tuple[GenState, str]:
    """Build the page in `folder` from the writer's scripted pages; returns
    the state and all the text the writers received."""
    settings = {"multi_file_artifacts": over.pop("multi_file_artifacts", False)}
    if builder == "pipeline":
        state = _state(folder, _pipeline_session(**settings), **over)
        kickoffs = _pipeline(state, monkeypatch, *scripts)
        assert await orchestrator._gen_verify_frontend(state) is None
        return state, "".join(kickoffs)
    bound = observed_data.strip_binding((folder / "index.html").read_text()) != (folder / "index.html").read_text()
    replies, sent = iter([*[component_page.FALLBACK] * bound, *map(_page, scripts)]), []

    async def stream(**kwargs):
        sent.append(str(kwargs["messages"]) + kwargs["system"])
        yield StreamComplete(LLMResponse(content=next(replies)))

    monkeypatch.setattr(fast_static.verifiers, "verify_frontend_live", lambda *a, **kw: BrowserCheck(status="passed"))
    session = SimpleNamespace(_llm=SimpleNamespace(code_stream=stream), history=[], _settings=SimpleNamespace(**settings))
    state = _state(folder, session, act_first=True, **over)
    assert (await fast_static.run(state))["status"] == "generated"
    return state, "".join(sent)


NEW_ROWS = "<script>const rows = [{Id: 'CO-1', Value: 905}, {Id: 'CO-2', Value: 906}];</script>"


@pytest.mark.parametrize("builder", ["direct", "pipeline"])
@pytest.mark.parametrize("brought", [
    {"known_data": _TABLE, "known_data_verified": ["orders"]},
    {"known_data": f"From scratchpad `main`:\n{_TABLE}", "unsaved_sources": ["orders"]},
    {"scratchpad_execs": [{"code": "x"}], "unsaved_sources": ["orders"]},
    {"web_calls": [{"kind": "web_fetch"}]},
], ids=["pasted", "beside-a-scratchpad", "cell", "web"])
async def test_an_edit_after_newer_rows_does_not_bring_the_old_ones_back(tmp_path, monkeypatch, builder, brought):
    """The page that shows newer rows goes without the old data. Kept in the
    page, that data would pass for the page's own on the next edit."""
    (tmp_path / "index.html").write_text(observed_data.bind(_page(READS), {observed_data.identity(ROWS): ROWS}))
    _, seen = await _build(tmp_path, monkeypatch, builder, NEW_ROWS, declared_sources=["orders"], **brought)
    assert "do not read window.ARTIFACT_DATA at all" in seen
    assert "CO-19" not in (tmp_path / "index.html").read_text()
    state, _ = await _build(tmp_path, monkeypatch, builder, NEW_ROWS + "<style>h1{color:blue}</style>")
    page = (tmp_path / "index.html").read_text()
    assert "905" in page and "blue" in page and state.verify_warnings == []


@pytest.mark.parametrize("older, script, kept", [
    (True, "ARTIFACT_DATA", True), (True, "ARTIFACT_PLACES", True), (True, "", False), (False, "", True),
], ids=["read", "places-read", "unread", "unread-but-current"])
def test_only_older_data_the_page_does_not_read_is_left_out(older, script, kept):
    page = page_data.PageData(data={"k": ROWS}, older_rules="newer wins" if older else "")
    code = observed_data.bind(_page(f"<script>show(window.{script})</script>"), page.data)
    assert page.bound_in(code) == (page.data if kept else {})


@pytest.mark.parametrize("builder", ["direct", "pipeline"])
async def test_one_corrected_value_leaves_the_other_rows_in_the_page(tmp_path, monkeypatch, builder):
    (tmp_path / "index.html").write_text(observed_data.bind(_page(READS), {observed_data.identity(ROWS): ROWS}))
    fixed = READS + "<script>rows[3].Value = 999;</script>"
    _, seen = await _build(tmp_path, monkeypatch, builder, fixed, known_data="CO-3 is now 999",
                           known_data_verified=["orders"], declared_sources=["orders"])
    assert "20 elements" in seen and "CO-3 is now 999" in seen
    assert _bound(tmp_path) == [ROWS]


PROGRAM = "await CoworkPage({title:'Orders',lang:'en',sections:[{type:'text',title:'Orders',text:'%s'}]});"


async def test_a_component_page_that_went_without_data_stays_a_program(tmp_path, monkeypatch):
    """The compiled page is too long for one HTML reply, and its program holds the only copy of the rows."""
    (tmp_path / "index.html").write_text(observed_data.bind(
        component_page.document("const d = window.ARTIFACT_DATA; " + PROGRAM % "old"), {observed_data.identity(ROWS): ROWS}))
    replies, sent = iter([PROGRAM % "CO-1 905", PROGRAM % "CO-1 905, blue"]), []

    async def stream(**kwargs):
        sent.append(kwargs)
        yield StreamComplete(LLMResponse(content=next(replies)))

    monkeypatch.setattr(fast_static.verifiers, "verify_frontend_live", lambda *a, **kw: BrowserCheck(status="passed"))
    for over in ({"known_data": _TABLE}, {}):
        state = _state(tmp_path, SimpleNamespace(_llm=SimpleNamespace(code_stream=stream), history=[]), act_first=True, **over)
        assert (await fast_static.run(state))["status"] == "generated"
        assert _bound(tmp_path) == []
    newer, look_only = (call["system"] for call in sent)
    assert newer.startswith(component_page.SYSTEM) and "holds newer or missing values" in newer
    assert look_only.startswith(component_page.SYSTEM) and "this page has no window.ARTIFACT_DATA" in look_only
    kickoff = str(sent[1]["messages"])
    assert "CO-1 905" in kickoff and len(kickoff) < 5000


@pytest.mark.parametrize("over, whole", [
    ({"known_data_marked": True}, True), ({"unsaved_sources": ["orders"]}, True), ({}, False),
], ids=["marked", "not-saved", "all-saved"])
async def test_rows_the_file_may_lack_reach_the_direct_writer_whole(tmp_path, monkeypatch, over, whole):
    _save(tmp_path, {"sites": [{"Name": f"S{i}"} for i in range(20)]})
    (tmp_path / "index.html").write_text(observed_data.bind(_page(READS), {observed_data.identity(ROWS): ROWS}))
    rows = "Id,Value\n" + "\n".join(f"CO-{i},{i * 7}" for i in range(300))
    _, seen = await _build(tmp_path, monkeypatch, "direct", READS, known_data=rows, **over)
    assert ("CO-150,1050" in seen) is whole


async def test_a_finish_that_marks_known_data_beside_a_cell_is_remembered(tmp_path, monkeypatch):
    state = _state(tmp_path, known_data=_TABLE)
    await _gather(state, monkeypatch, _exec(), _finish(mark="known_data", sources=("orders", "sites")), cells=[_save])
    assert state.known_data_marked and state.known_data_verified == [] and state.unsaved_sources == []


@pytest.mark.parametrize("abandoned", [False, True])
async def test_the_direct_writer_deletes_the_data_files_its_page_does_not_read(tmp_path, monkeypatch, abandoned):
    data = {observed_data.identity(ROWS): ROWS}
    (tmp_path / "index.html").write_text(observed_data.bind(_page(READS), data, as_files=True))
    (tmp_path / "data").mkdir()
    for rel, text in observed_data.data_file_texts(data).items():
        (tmp_path / rel).write_text(text)
    stop = threading.Event()
    if abandoned:
        stop.set()
    state, _ = await _build(
        tmp_path, monkeypatch, "direct", NEW_ROWS, known_data=_TABLE, multi_file_artifacts=True, abandoned=stop)
    assert len(list((tmp_path / "data").iterdir())) == (2 if abandoned else 0)


async def test_files_a_failed_attempt_wrote_are_not_named_after_they_are_deleted(tmp_path, monkeypatch):
    (tmp_path / "index.html").write_text(observed_data.bind(_page(READS), {observed_data.identity(ROWS): ROWS}))
    state = _state(tmp_path, _pipeline_session(multi_file_artifacts=True), known_data=_TABLE)
    _pipeline(state, monkeypatch, READS, NEW_ROWS)
    checks = iter([BrowserCheck(status="failed", verdict=VerifyResult(errors=["blank"])), BrowserCheck(status="passed")])
    monkeypatch.setattr(orchestrator.verifiers, "verify_frontend_live", lambda *a, **kw: next(checks))
    assert await orchestrator._gen_verify_frontend(state) is None
    assert state.files_written == ["index.html"] and list((tmp_path / "data").iterdir()) == []


async def test_replaced_data_files_are_not_published_with_the_page(tmp_path, monkeypatch):
    data = {observed_data.identity(ROWS): ROWS}
    (tmp_path / "index.html").write_text(observed_data.bind(_page(READS), data, as_files=True))
    (tmp_path / "data").mkdir()
    for rel, text in observed_data.data_file_texts(data).items():
        (tmp_path / rel).write_text(text)
    state = _state(tmp_path, _pipeline_session(multi_file_artifacts=True), known_data=_TABLE,
                   known_data_verified=["orders"])
    failed = BrowserCheck(status="failed", verdict=VerifyResult(errors=["blank page"]))
    _pipeline(state, monkeypatch, *["<script>const rows = [5, 6];</script>"] * 3)
    passed = orchestrator.verifiers.verify_frontend_live
    monkeypatch.setattr(orchestrator.verifiers, "verify_frontend_live", lambda *a, **kw: failed)
    assert isinstance(await orchestrator._gen_verify_frontend(state), BrowserCheckFailed)
    # A failed build puts the old page back, and that page needs its data.
    assert len(list((tmp_path / "data").iterdir())) == 2
    (tmp_path / "index.html").write_text(observed_data.bind(_page(READS), data, as_files=True))
    monkeypatch.setattr(orchestrator.verifiers, "verify_frontend_live", passed)
    assert await orchestrator._gen_verify_frontend(state) is None
    assert list((tmp_path / "data").iterdir()) == []


def test_data_goes_into_a_page_without_html_and_head_tags(tmp_path):
    page = tmp_path / "index.html"
    page.write_text(f"<!doctype html>\n<title>KPI</title><body>{READS}</body>")
    data = {observed_data.identity(ROWS): ROWS}
    assert orchestrator._bind_page_data(_state(tmp_path, _pipeline_session()), page, page_data.PageData(data=data)) == ""
    text = page.read_text()
    assert text.startswith("<!doctype html><head>") and _bound(tmp_path) == [ROWS]
    assert text.index("ARTIFACT_DATA") < text.index("<title>")


async def test_a_slide_deck_may_leave_its_data_unread(tmp_path, monkeypatch):
    _save(tmp_path)
    deck = {"user_request": "Make a slide deck about late orders", "agent_understanding": "A slide deck"}
    state = _state(tmp_path, _pipeline_session(), **deck)
    monkeypatch.setattr(orchestrator.verifiers, "verify_frontend", lambda *a, **kw: VerifyResult())
    assert len(_pipeline(state, monkeypatch, MAKES_UP)) == 0
    assert await orchestrator._gen_verify_frontend(state) is None
    assert not any("written by the model" in w for w in state.verify_warnings)

    async def stream(**kwargs):
        yield StreamComplete(LLMResponse(content=_page(MAKES_UP)))

    monkeypatch.setattr(fast_static.verifiers, "verify_frontend", lambda *a, **kw: VerifyResult())
    direct = _state(tmp_path, SimpleNamespace(_llm=SimpleNamespace(code_stream=stream), history=[]), act_first=True, **deck)
    assert (await fast_static.run(direct))["status"] == "generated"
    assert not any("written by the model" in w for w in direct.verify_warnings)


async def test_a_page_the_data_cannot_go_into_fails_its_check(tmp_path, monkeypatch):
    _save(tmp_path)
    state = _state(tmp_path, _pipeline_session())
    monkeypatch.setattr(orchestrator.observed_data, "bind", lambda *a, **kw: (_ for _ in ()).throw(ValueError("no head")))
    kickoffs = _pipeline(state, monkeypatch, READS, READS)
    assert "could not put the data into the page: no head" in await orchestrator._gen_verify_frontend(state)
    assert "no head" in kickoffs[1]


async def test_the_direct_writer_sees_newer_data_beside_the_old(tmp_path, monkeypatch):
    (tmp_path / "index.html").write_text(observed_data.bind(_page(READS), {observed_data.identity(ROWS): ROWS}))
    replies, sent = iter([component_page.FALLBACK, _page(READS)]), []

    async def stream(**kwargs):
        sent.append(str(kwargs["messages"]) + kwargs["system"])
        yield StreamComplete(LLMResponse(content=next(replies)))

    monkeypatch.setattr(fast_static.verifiers, "verify_frontend_live", lambda *a, **kw: BrowserCheck(status="passed"))
    state = _state(tmp_path, SimpleNamespace(_llm=SimpleNamespace(code_stream=stream), history=[]), act_first=True,
                   unsaved_sources=["orders"])
    state.messages = [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "c", "name": "scratchpad", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c", "content": "CO-NEW"}]},
    ]
    assert (await fast_static.run(state))["status"] == "generated"
    assert all("CO-NEW" in s and "lack a part of it: orders" in s for s in sent)


def test_a_refused_save_does_not_take_the_read_with_it():
    """With write approval on, a cell that overwrites an earlier build's file
    does not run, so the fetch must not read in that same cell."""
    folder = Path("/artifacts/kpi")
    own_cell = "in a cell of its own"
    assert own_cell in prompts.build_fetch_data_system_prompt(folder, read_only=True, saves_page_data=True)
    assert own_cell not in prompts.build_fetch_data_system_prompt(folder, read_only=True)
    assert own_cell in discovery_prompts._gathering_instruction(False)


@pytest.mark.parametrize("page, this_runs, kept", [
    (READS, False, True), ("", False, False), ("", True, True),
], ids=["page-binds-it", "page-went-without", "this-runs-file"])
async def test_a_new_save_keeps_the_files_rows_only_while_they_are_in_use(tmp_path, monkeypatch, page, this_runs, kept):
    """The file outlives a page that showed newer rows: carried over, its rows would come back as new."""
    state = _state(tmp_path, _pipeline_session())
    assert "carry over" not in discovery_prompts.build_call_kickoff(state)
    _save(tmp_path)
    state.handoff_before = None if this_runs else static_gathering.fingerprint(tmp_path)
    data = {observed_data.identity(ROWS): ROWS} if page else None
    (tmp_path / "index.html").write_text(observed_data.bind(_page(page), data))
    seen = {}

    async def loop(**kwargs):
        seen.update(kwargs)
        return {"files_written": [], "rounds_used": 1, "summary": "s", "scratchpad_execs": []}

    monkeypatch.setattr(orchestrator.engine, "_run_loop", loop)
    await orchestrator._fetch_data_sample(state=state)
    assert ("carry over what it still shows" in discovery_prompts.build_call_kickoff(state)) is kept
    assert ("Keep what the file holds" in seen["system"]) is kept
    assert ("keep the rows of the file" in page_data.save_request(state, ["orders"], "")) is kept


async def test_a_page_that_fails_in_the_browser_still_says_its_data_was_not_saved(tmp_path, monkeypatch):
    state = _state(tmp_path, _pipeline_session(), unsaved_sources=["orders"])
    _pipeline(state, monkeypatch, MAKES_UP, MAKES_UP)
    failed = BrowserCheck(status="failed", verdict=VerifyResult(errors=["blank page"]))
    monkeypatch.setattr(orchestrator.verifiers, "verify_frontend_live", lambda *a, **kw: failed)
    result = await orchestrator._gen_verify_frontend(state)
    assert isinstance(result, BrowserCheckFailed)
    assert result.warnings == (page_data.NOT_SAVED_WARNING + "orders",)
    state.skipped_steps = [SkippedStep(description="Save the orders", change="write")]
    assert orchestrator.with_skipped_steps(state=state, result=result).warnings[0] == result.warnings[0]

    async def stream(**kwargs):
        yield StreamComplete(LLMResponse(content=_page(MAKES_UP)))

    direct = _state(tmp_path, SimpleNamespace(_llm=SimpleNamespace(code_stream=stream), history=[]), act_first=True,
                    unsaved_sources=["orders"])
    monkeypatch.setattr(fast_static.verifiers, "verify_frontend_live", lambda *a, **kw: failed)
    assert (await fast_static.run(direct)).warnings == (page_data.NOT_SAVED_WARNING + "orders",)


async def test_a_page_that_ignored_its_data_and_failed_in_the_browser_says_both(tmp_path, monkeypatch):
    _save(tmp_path)
    state = _state(tmp_path, _pipeline_session())
    _pipeline(state, monkeypatch, READS, MAKES_UP)
    failed = BrowserCheck(status="failed", verdict=VerifyResult(errors=["blank page"]))
    monkeypatch.setattr(orchestrator.verifiers, "verify_frontend_live", lambda *a, **kw: failed)
    result = await orchestrator._gen_verify_frontend(state)
    assert len(result.warnings) == 1 and "figures were written by the model" in result.warnings[0]


async def test_newer_data_that_was_not_saved_is_named_beside_the_old(tmp_path, monkeypatch):
    """The page keeps its earlier data, but the writer is told what is newer
    and may leave the old rows unread."""
    (tmp_path / "index.html").write_text(observed_data.bind(_page(READS), {observed_data.identity(ROWS): ROWS}))
    state = _state(tmp_path, _pipeline_session(), unsaved_sources=["orders"])
    kickoffs = _pipeline(state, monkeypatch, MAKES_UP)
    assert await orchestrator._gen_verify_frontend(state) is None
    assert page_data.OLDER_RULES.format(sources=": orders") in kickoffs[0]
    assert state.verify_warnings == [page_data.NOT_SAVED_WARNING + "orders"]


async def _data_loop(state: GenState, monkeypatch, *, save) -> None:
    """The data loop with a scripted plan and one fetch, whose cell runs `save`."""
    async def decide(state, schema, prompt, node):
        if schema is RequiredData:
            return RequiredData(reasoning="r", items=[RequiredDataItem(name="rows", where="db", why="table")])
        return FetchVerdict(reasoning="r", possible=True)

    async def loop(**kwargs):
        if save is not None:
            save(state.artifact_path)
        cell = {"scratchpad": "main", "code": "load()", "output": "2 of 169 rows", "ok": True}
        return {"files_written": [], "rounds_used": 1, "summary": "s", "scratchpad_execs": [cell]}

    monkeypatch.setattr(orchestrator, "_decide", decide)
    monkeypatch.setattr(orchestrator.engine, "_run_loop", loop)
    assert await orchestrator._data_phase(state) is None


@pytest.mark.parametrize("artifact_type, save, unsaved", [
    ("html-app", None, ["orders", "returns"]),
    ("html-app", _save, ["orders"]),
    ("fullstack-stateless-app", None, ["orders"]),
], ids=["not-saved", "saved", "fullstack"])
async def test_the_data_loop_records_what_it_read_and_did_not_save(tmp_path, monkeypatch, artifact_type, save, unsaved):
    """A saved fetch answers only for the sources it was sent to read."""
    state = _state(tmp_path, _pipeline_session(), artifact_type=artifact_type, gathering_complete=True,
                   unverified_sources=["returns"], unsaved_sources=["orders"])
    await _data_loop(state, monkeypatch, save=save)
    assert state.unsaved_sources == unsaved


@pytest.mark.parametrize("save, unsaved", [(None, ["orders", "rows"]), (_save, [])], ids=["not-saved", "saved"])
async def test_the_data_loop_answers_for_a_gathering_that_never_finished(tmp_path, monkeypatch, save, unsaved):
    state = _state(tmp_path, _pipeline_session(), unsaved_sources=["orders"])
    await _data_loop(state, monkeypatch, save=save)
    assert state.unsaved_sources == unsaved


async def test_the_data_loop_saves_an_html_apps_rows(tmp_path, monkeypatch):
    seen = {}

    async def loop(**kwargs):
        seen.update(kwargs)
        return {"files_written": [], "rounds_used": 1, "summary": "s", "scratchpad_execs": []}

    monkeypatch.setattr(orchestrator.engine, "_run_loop", loop)
    for artifact_type, saves in (("html-app", True), ("fullstack-stateless-app", False)):
        await orchestrator._fetch_data_sample(state=_state(tmp_path, _pipeline_session(), artifact_type=artifact_type))
        assert (str(tmp_path / "observed-data.json") in seen["system"]) is saves
        assert ("small SAMPLE" in seen["system"]) is not saves


# ── A call that continues the run ────────────────────────────────────────────

@pytest.mark.parametrize("entry, binds", [
    (cp.ENTRY_SPEC, True), (cp.ENTRY_GENERATE, True), (cp.ENTRY_NEW_ITERATION, False),
])
def test_only_a_continued_run_binds_the_file_an_earlier_call_saved(tmp_path, entry, binds):
    _save(tmp_path)
    orchestrator._save_checkpoint(_state(tmp_path), cp.STAGE_SPEC_WRITTEN)
    again = _state(tmp_path, handoff_before=static_gathering.fingerprint(tmp_path))
    engine._restore(again, cp.load(tmp_path), entry=entry)
    assert (list(page_data.collect(again, "").data.values()) == [ROWS]) is binds


def test_a_file_changed_since_the_checkpoint_is_not_the_runs(tmp_path):
    _save(tmp_path)
    orchestrator._save_checkpoint(_state(tmp_path), cp.STAGE_SPEC_WRITTEN)
    _save(tmp_path, {"orders": []})
    again = _state(tmp_path, handoff_before=static_gathering.fingerprint(tmp_path))
    engine._restore(again, cp.load(tmp_path), entry=cp.ENTRY_GENERATE)
    assert page_data.collect(again, "").data == {}


@pytest.mark.parametrize("known_data", [POINTER, f"First rows, from scratchpad `main`:\n{_TABLE}"],
                         ids=["pointer", "first-rows"])
def test_a_correction_that_brings_no_rows_keeps_the_saved_file(tmp_path, known_data):
    """The redraw may mark a source `known_data` for the text the first call
    already had: that text is no newer than the file."""
    _save(tmp_path)
    first = _state(tmp_path, known_data=known_data, declared_sources=["orders"], gathering_complete=True)
    orchestrator._save_checkpoint(first, cp.STAGE_AWAITING_CONFIRMATION)
    page = page_data.collect(_continued(tmp_path, known_data_verified=["orders"]), "")
    assert list(page.data.values()) == [ROWS] and page.must_be_read
    # The same text typed again in other words brings no values.
    page = page_data.collect(_continued(tmp_path, known_data="Now: " + known_data, known_data_verified=["orders"]), "")
    assert list(page.data.values()) == [ROWS] and page.must_be_read


@pytest.mark.parametrize("known_data", ["Id,Value\nNEW-1,5\nNEW-2,6", "CO-3 is now 999"], ids=["rows", "one-value"])
def test_a_third_call_remembers_that_the_known_data_came_after_the_file(tmp_path, known_data):
    """Call 2 brings the correction and stops, call 3 only continues. The
    writer sees both, and may leave the file's rows unread."""
    _save(tmp_path)
    first = _state(tmp_path, declared_sources=["orders"], gathering_complete=True)
    orchestrator._save_checkpoint(first, cp.STAGE_AWAITING_CONFIRMATION)
    second = _continued(tmp_path, known_data=known_data, known_data_verified=["orders"])
    orchestrator._save_checkpoint(second, cp.STAGE_PRD_WRITTEN)
    for state in (second, _continued(tmp_path, entry=cp.ENTRY_SPEC)):
        page = page_data.collect(state, "")
        assert list(page.data.values()) == [ROWS] and page.may_be_older and not page.must_be_read


async def _redraw(state: GenState, *sources: str, mark: str) -> None:
    reply = _call("finish_gathering", artifact_type="html-app", summary="s", data_sources=list(sources),
                  data_findings=[{"source": mark, "verified_by": "known_data"}])
    reply.content = "A brief"
    model = AsyncMock(return_value=reply)
    state.session._llm = StreamingLLM(plan=model, code=model)
    await redraw_brief(state)


@pytest.mark.parametrize("before, now, mark, unverified", [
    ("", "The returns (412 rows) are in scratchpad `main`, variable `ret`.", "returns", ["returns"]),
    (POINTER, POINTER + " Reloaded: now `orders_v2`.", "orders", ["orders", "returns"]),
    (POINTER, POINTER, "orders", ["returns"]),
    ("", _TABLE, "returns", []),
], ids=["new-source", "reloaded", "same-text", "rows"])
async def test_the_data_loop_reads_a_source_a_correction_only_points_to(tmp_path, before, now, mark, unverified):
    _save(tmp_path)
    first = _state(tmp_path, known_data=before, declared_sources=["orders"], gathering_complete=True)
    orchestrator._save_checkpoint(first, cp.STAGE_AWAITING_CONFIRMATION)
    state = _continued(tmp_path, known_data=now)
    await _redraw(state, "orders", "returns", mark=mark)
    assert state.unverified_sources == unverified


@pytest.mark.parametrize("marked, stops", [(["orders"], False), ([], True)], ids=["pasted", "not-in-the-text"])
async def test_rows_the_data_loop_cannot_read_again_do_not_stop_the_build(tmp_path, monkeypatch, marked, stops):
    """A data stop asks the agent for exactly this: the rows, and the scratchpad's name."""
    async def cannot(state, schema, prompt, node):
        if schema is RequiredData:
            return RequiredData(reasoning="r", items=[RequiredDataItem(name="orders", where="main", why="table")])
        return FetchVerdict(reasoning="The scratchpad is gone.", possible=False)

    monkeypatch.setattr(orchestrator, "_decide", cannot)
    first = _state(tmp_path, declared_sources=["orders"], gathering_complete=True)
    orchestrator._save_checkpoint(first, cp.STAGE_AWAITING_CONFIRMATION)
    state = _continued(tmp_path, known_data=f"From scratchpad `main`:\n{_TABLE}")
    await _redraw(state, "orders", mark=(marked or ["none"])[0])
    state.unverified_sources, state.session = ["orders"], _pipeline_session()
    error = await orchestrator._data_phase(state)
    assert bool(error) is bool(state.error) is stops
    assert state.unsaved_sources == ([] if stops else ["orders"])
    if not stops:
        page_data.collect(state, "")
        assert "wrote out in full needs no check" in state.verify_warnings[0]


async def test_a_correction_settles_the_unsaved_sources_it_covers_or_drops(tmp_path):
    first = _state(tmp_path, declared_sources=["orders", "returns", "sites"], gathering_complete=True,
                   unsaved_sources=["orders", "returns", "sites"])
    orchestrator._save_checkpoint(first, cp.STAGE_AWAITING_CONFIRMATION)
    state = _continued(tmp_path, known_data=_TABLE)
    await _redraw(state, "orders", "sites", mark="orders")
    assert state.unsaved_sources == ["sites"]


@pytest.mark.parametrize("known_data, unsaved", [(POINTER, ["orders"]), (_TABLE, [])], ids=["pointer", "rows"])
async def test_the_data_loop_reports_rows_it_took_on_the_models_word(tmp_path, monkeypatch, known_data, unsaved):
    async def nothing_missing(state, schema, prompt, node):
        return RequiredData(reasoning="the known data has it", items=[])

    monkeypatch.setattr(orchestrator, "_decide", nothing_missing)
    state = _state(tmp_path, _pipeline_session(), known_data=known_data, declared_sources=["orders"],
                   unverified_sources=["orders"], gathering_complete=True)
    assert await orchestrator._data_phase(state) is None
    assert state.unsaved_sources == unsaved


def test_web_data_read_after_the_file_may_be_newer(tmp_path):
    _save(tmp_path)
    orchestrator._save_checkpoint(_state(tmp_path), cp.STAGE_AWAITING_CONFIRMATION)
    page = page_data.collect(_continued(tmp_path, web_calls=[{"kind": "web_fetch"}]), "")
    assert list(page.data.values()) == [ROWS] and page.may_be_older


async def test_a_file_saved_by_a_gathering_that_never_finished_counts(tmp_path, monkeypatch):
    text = LLMResponse(content="Saved.", usage=Usage(input_tokens=1, output_tokens=1))
    state = _state(tmp_path, unsaved_sources=["orders"])
    await _gather(state, monkeypatch, _exec(), text, cells=[_save])
    assert state.unsaved_sources == []


async def test_a_file_saved_only_after_a_nudge_counts(tmp_path, monkeypatch):
    text = LLMResponse(content="Done.", usage=Usage(input_tokens=1, output_tokens=1))
    state = _state(tmp_path, act_first=True)
    await _gather(state, monkeypatch, _exec(), text, _exec(), cells=[None, _save], run=fast_static.prepare)
    assert state.gathering_complete and state.unsaved_sources == []


def test_a_file_that_changed_between_two_calls_is_reported(tmp_path):
    _save(tmp_path)
    orchestrator._save_checkpoint(_state(tmp_path), cp.STAGE_PRD_WRITTEN)
    _save(tmp_path, {"orders": []})
    again = _state(tmp_path, handoff_before=static_gathering.fingerprint(tmp_path))
    engine._restore(again, cp.load(tmp_path), entry=cp.ENTRY_SPEC)
    page_data.collect(again, "")
    assert "an earlier call saved" in again.verify_warnings[0]


@pytest.mark.parametrize("brought, must_read", [
    ({}, True),
    ({"known_data": "Id,Value\nNEW-1,5\nNEW-2,6"}, False),
    ({"known_data": POINTER, "known_data_verified": ["orders"]}, False),
    ({"web_calls": [{"kind": "web_fetch"}]}, False),
    ({"scratchpad_execs": [{"code": "x"}]}, False),
    ({"web_notes": "price 42", "entry": cp.ENTRY_SPEC}, False),
    ({"web_notes": "price 42", "entry": cp.ENTRY_NEW_ITERATION}, True),
], ids=["look-only", "pasted-rows", "pointer", "web", "cell", "web-in-this-run", "web-in-the-run-before"])
def test_the_pages_earlier_data_binds_a_page_only_when_nothing_newer_came(tmp_path, brought, must_read):
    """An edit keeps the page's data, but a page that shows the newer values instead is right."""
    page = observed_data.bind(_page(READS), {observed_data.identity(ROWS): ROWS})
    collected = page_data.collect(_state(tmp_path, **brought), page)
    assert list(collected.data.values()) == [ROWS] and collected.must_be_read is must_read
    assert (page_data.OLDER_RULES.format(sources="") in collected.rules) is not must_read


async def test_a_file_from_an_earlier_turn_is_not_this_calls_data(tmp_path, monkeypatch):
    _save(tmp_path)
    seen = []

    async def pipeline(state, *, entry):
        seen.append(page_data.collect(state, "").data)
        return {"status": "generated"}

    monkeypatch.setattr(orchestrator, "run", pipeline)
    session = _pipeline_session()
    session.act_first = False
    await engine.generate(session=session, artifact_type="html-app", artifact_path=tmp_path, slug="kpi",
                          user_request="A new page", agent_understanding="A new page")
    assert seen == [{}]


@pytest.mark.parametrize("saved, unverified, unsaved", [
    (False, ["returns"], ["orders", "sites"]), (True, [], ["orders"]),
], ids=["not-saved", "saved"])
def test_a_file_the_direct_writer_saved_is_not_read_again(tmp_path, saved, unverified, unsaved):
    restored = {"declared_sources": ["orders"], "unverified_sources": ["returns"], "known_data_verified": [],
                "unsaved_sources": ["sites"]}
    state = _state(tmp_path, unsaved_sources=["orders"])
    if saved:
        _save(tmp_path)
    engine._put_back_sources(state, restored)
    assert (state.unverified_sources, state.unsaved_sources) == (unverified, unsaved)


def test_a_fullstack_app_keeps_what_the_direct_writer_left(tmp_path):
    state = _state(tmp_path, artifact_type="fullstack-stateless-app")
    engine._put_back_sources(state, {"unverified_sources": ["orders"], "unsaved_sources": []})
    assert state.unverified_sources == []


@pytest.mark.parametrize("declines_in, saves", [("prepare", False), ("run", False), ("run", True)])
async def test_a_resumed_run_keeps_its_sources_when_the_direct_writer_gives_up(tmp_path, monkeypatch, declines_in, saves):
    """The resumed run does not gather again, so what the first call recorded
    about its sources must survive the direct writer's own gathering."""
    first = _state(tmp_path, known_data=_TABLE, declared_sources=["orders", "sites"], gathering_complete=True,
                   known_data_verified=["orders"], unsaved_sources=["sites"])
    orchestrator._save_checkpoint(first, cp.STAGE_SPEC_WRITTEN)
    seen = {}

    async def prepare(state):
        assert state.entry == cp.ENTRY_GENERATE
        fast_static.reset_discovery(state)
        state.declared_sources, state.unsaved_sources = ["other"], ["refreshed"]
        if saves:
            _save(tmp_path)
        return declines_in == "run"

    async def pipeline(state, *, entry):
        seen.update(entry=entry, declared=state.declared_sources, verified=state.known_data_verified,
                    unsaved=state.unsaved_sources)
        return {"status": "generated"}

    monkeypatch.setattr(fast_static, "prepare", prepare)
    monkeypatch.setattr(fast_static, "run", AsyncMock(return_value=None))
    monkeypatch.setattr(orchestrator, "run", pipeline)
    session = _pipeline_session()
    session.act_first = True
    await engine.generate(
        session=session, artifact_type="html-app", artifact_path=tmp_path, slug="kpi",
        user_request=first.user_request, agent_understanding=first.agent_understanding,
    )
    assert seen == {"entry": cp.ENTRY_GENERATE, "declared": ["orders", "sites"], "verified": ["orders"],
                    "unsaved": ["refreshed"] if saves else ["refreshed", "sites"]}


def test_collecting_twice_warns_once(tmp_path):
    state = _state(tmp_path)
    state.unsaved_sources = ["orders"]
    page_data.collect(state, "")
    page_data.collect(state, "")
    assert state.verify_warnings == [page_data.NOT_SAVED_WARNING + "orders"]


@pytest.mark.parametrize("entry", [cp.ENTRY_CONFIRM, cp.ENTRY_NEW_ITERATION])
def test_the_next_call_still_warns_about_unsaved_data(tmp_path, entry):
    """A new iteration starts from the page that shows those figures."""
    first = _state(tmp_path)
    first.unsaved_sources = ["orders"]
    orchestrator._save_checkpoint(first, cp.STAGE_AWAITING_CONFIRMATION)
    again = _state(tmp_path)
    engine._restore(again, cp.load(tmp_path), entry=entry)
    page_data.collect(again, "")
    assert again.verify_warnings == [page_data.NOT_SAVED_WARNING + "orders"]
