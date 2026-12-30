"""The data an html-app page shows comes from the file gathering saved, never
from rows a model copied: gathering is sent back once to save it, both page
builders bind it, and a page that ignores it is sent back once."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from anton.core.llm.provider import LLMResponse, StreamComplete, ToolCall, Usage
from anton.core.tools.generate_artifact import (
    component_page, engine, fast_static, observed_data, orchestrator, page_data, static_gathering,
)
from anton.core.tools.generate_artifact.discovery import checkpoint as cp
from anton.core.tools.generate_artifact.discovery import engine as discovery
from anton.core.tools.generate_artifact.discovery.notes import web_verified_sources
from anton.core.tools.generate_artifact.state import BrowserCheck, GenState, SkippedStep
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


def _finish(*, mark: str = "", artifact_type: str = "html-app") -> LLMResponse:
    findings = [{"source": "orders", "verified_by": mark}] if mark else []
    return _call("finish_gathering", artifact_type=artifact_type, summary="orders", data_sources=["orders"],
                 data_findings=findings)


async def _gather(state: GenState, monkeypatch, *rounds, cells=()) -> list[str]:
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
    await discovery.run_gathering_loop(state)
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


async def test_known_data_that_names_a_scratchpad_is_not_the_data(tmp_path, monkeypatch):
    state = _state(tmp_path, known_data=POINTER)
    results = await _gather(
        state, monkeypatch, _finish(mark="known_data"), _exec(), _finish(), cells=[_save])
    assert "Not finished" in results[0]
    assert state.gathering_complete and state.known_data_verified == []


async def test_values_pasted_in_known_data_need_no_file(tmp_path, monkeypatch):
    state = _state(tmp_path, known_data="site,qty\nToronto,4")
    await _gather(state, monkeypatch, _finish(mark="known_data"))
    assert state.gathering_complete and state.unsaved_sources == []


_TABLE = "Id,Value\nCO-1,5\nCO-2,6"


@pytest.mark.parametrize("known_data, unsaved", [
    (POINTER, ["orders"]),
    ("- 169 rows, 3 statuses\n- from pad `main`\n- total 42", ["orders"]),
    (f"From scratchpad `main`, cell 2:\n{_TABLE}", []),
    ('From scratchpad `main`: [{"Id": "CO-1"}, {"Id": "CO-2"}, {"Id": "CO-3"}]', []),
], ids=["pointer", "description", "csv", "json"])
async def test_rows_pasted_next_to_a_scratchpads_name_are_accepted_on_the_second_finish(
    tmp_path, monkeypatch, known_data, unsaved,
):
    """The first rows of a table look like all of it, so the call is sent back
    either way; the result warns only when no rows were pasted."""
    state = _state(tmp_path, known_data=known_data)
    results = await _gather(state, monkeypatch, _finish(mark="known_data"), _finish(mark="known_data"))
    assert "Not finished" in results[0]
    assert state.gathering_complete and state.unsaved_sources == unsaved


async def test_only_an_html_app_needs_the_file(tmp_path, monkeypatch):
    state = _state(tmp_path, artifact_type="fullstack-stateless-app", known_data=POINTER)
    await _gather(state, monkeypatch, _exec(), _finish(artifact_type="fullstack-stateless-app"))
    assert state.gathering_complete and state.unsaved_sources == []


async def test_a_refused_cell_is_not_asked_for_again(tmp_path, monkeypatch):
    state = _state(tmp_path, skipped_steps=[SkippedStep(description="Save the orders", change="write")])
    await _gather(state, monkeypatch, _exec(), _finish())
    assert state.gathering_complete and state.unsaved_sources == ["orders"]


async def test_the_last_round_finishes_without_the_file(tmp_path, monkeypatch):
    monkeypatch.setattr(discovery, "MAX_ROUNDS", 2)
    state = _state(tmp_path)
    await _gather(state, monkeypatch, _exec(), _finish())
    assert state.gathering_complete and state.unsaved_sources == ["orders"]


def test_a_source_read_from_the_web_needs_no_file(tmp_path):
    finish = _finish(mark="https://example.com/orders").tool_calls[0].input
    state = _state(tmp_path, scratchpad_execs=[{"code": "x"}], web_calls=[{"kind": "web_fetch"}])
    state.declared_sources = ["orders"]
    assert web_verified_sources(finish) == {"orders"}
    assert page_data.unsaved_sources(state, finish) == []
    state.web_calls = []
    assert page_data.unsaved_sources(state, finish) == ["orders"]


# ── The page reads the data ──────────────────────────────────────────────────

@pytest.mark.parametrize("script, data, retry, tier", [
    (READS, {"k": ROWS}, True, None),
    (MAKES_UP, {"k": ROWS}, True, "errors"),
    (MAKES_UP, {"k": ROWS}, False, "warnings"),
    (MAKES_UP, {"k": {"total": 42, "sites": [1, 2]}}, True, None),
    (MAKES_UP, {}, True, None),
], ids=["reads", "ignores", "ignores-again", "nothing-hidden", "no-data"])
def test_a_page_must_read_rows_it_was_only_shown_samples_of(script, data, retry, tier):
    page = observed_data.bind(_page(script), data)
    verdict = verify_reads_page_data(page, data, retry=retry)
    assert (bool(verdict.errors), bool(verdict.warnings)) == (tier == "errors", tier == "warnings")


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


async def test_an_edit_with_rows_the_caller_passed_drops_the_old_data(tmp_path, monkeypatch):
    (tmp_path / "index.html").write_text(observed_data.bind(_page(READS), {observed_data.identity(ROWS): ROWS}))
    state = _state(tmp_path, _pipeline_session(), known_data_verified=["orders"])
    kickoffs = []

    async def edit_in_place(**kwargs):
        kickoffs.append(str(kwargs["kickoff"]))
        return {"files_written": ["index.html"], "rounds_used": 1, "summary": "s"}

    monkeypatch.setattr(orchestrator.engine, "_run_loop", edit_in_place)
    monkeypatch.setattr(orchestrator.verifiers, "verify_frontend_live", lambda *a, **kw: BrowserCheck(status="passed"))
    assert await orchestrator._gen_verify_frontend(state) is None
    assert page_data.REPLACED_RULES in kickoffs[0]
    assert "CO-19" not in (tmp_path / "index.html").read_text()


async def test_a_page_the_data_cannot_go_into_fails_its_check(tmp_path, monkeypatch):
    _save(tmp_path)
    state = _state(tmp_path, _pipeline_session())
    monkeypatch.setattr(orchestrator.observed_data, "bind", lambda *a, **kw: (_ for _ in ()).throw(ValueError("no head")))
    kickoffs = _pipeline(state, monkeypatch, READS, READS)
    assert "could not put the data into the page: no head" in await orchestrator._gen_verify_frontend(state)
    assert "no head" in kickoffs[1]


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


def test_collecting_twice_warns_once(tmp_path):
    state = _state(tmp_path)
    state.unsaved_sources = ["orders"]
    page_data.collect(state, "")
    page_data.collect(state, "")
    assert state.verify_warnings == [page_data.NOT_SAVED_WARNING + "orders"]


def test_a_continued_run_still_warns_about_unsaved_data(tmp_path):
    first = _state(tmp_path)
    first.unsaved_sources = ["orders"]
    orchestrator._save_checkpoint(first, cp.STAGE_AWAITING_CONFIRMATION)
    again = _state(tmp_path)
    engine._restore(again, cp.load(tmp_path), entry=cp.ENTRY_CONFIRM)
    page_data.collect(again, "")
    assert again.verify_warnings == [page_data.NOT_SAVED_WARNING + "orders"]
