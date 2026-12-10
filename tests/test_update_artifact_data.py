"""update_artifact_data: a data refresh that keeps the page and its reads."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from anton.core.artifact_editor.checkers import CheckResult, Finding
from anton.core.artifacts import ArtifactStore
from anton.core.tools.generate_artifact import observed_data
from anton.core.tools.tool_handlers import PageKey
from anton.core.tools.update_artifact_data import _script_json, handle_update_artifact_data, shape_gaps

# The shape of the staging "MindsHub Cowork Observability" artifact's data.
OLD = {
    "source": {"name": "PostHog", "queried_at": "2026-11-27T09:00:00Z"},
    "scope": {"from": "2026-11-20", "to": "2026-11-27"},
    "aggregates": {
        "daily": [{"day": "2026-11-26", "turns": 120, "errors": 3},
                  {"day": "2026-11-27", "turns": 131, "errors": None}],
        "total_turns": 251,
    },
    "validation": {"ok": True},
}
NEW = {
    "source": {"name": "PostHog", "queried_at": "2026-12-04T09:00:00Z"},
    "scope": {"from": "2026-11-27", "to": "2026-12-04"},
    "aggregates": {
        "daily": [{"day": "2026-12-03", "turns": 140, "errors": 1},
                  {"day": "2026-12-04", "turns": 152, "errors": 0},
                  {"day": "2026-12-05", "turns": 9, "errors": 0}],
        "total_turns": 301,
        "p95_latency_ms": 2400,
    },
    "validation": {"ok": True},
}
KEY = observed_data.identity(OLD)
PAGE = observed_data.bind(
    "<!DOCTYPE html><html><head><title>Obs</title></head><body><div id=t></div>"
    f"<script>document.getElementById('t').textContent=window.ARTIFACT_DATA[{json.dumps(KEY)}]"
    ".aggregates.total_turns;</script></body></html>",
    {KEY: OLD},
)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("ANTON_RENDER_CHECK_URL", raising=False)


def _session(tmp_path):
    return SimpleNamespace(
        _workspace=SimpleNamespace(base=tmp_path, artifacts_dir=tmp_path / "artifacts"), _settings=None,
        _page_checks={}, _repair_cells={}, _out_of_repairs=set(), _artifacts_touched=set(),
        _session_id="conv-1", _turn_count=0, _failed_views={}, _unverified_findings_listed=set(),
    )


def _artifact(tmp_path, page=PAGE):
    store = ArtifactStore(tmp_path / "artifacts")
    artifact = store.create(name="Observability", description="obs", type="html-app", primary="index.html")
    folder = store.folder_for(artifact.slug)
    (folder / "index.html").write_text(page)
    (folder / "observed-data.json").write_text(json.dumps(OLD))
    return store, artifact.slug, folder


def _data_file(tmp_path, value):
    path = tmp_path / "fresh.json"
    path.write_text(json.dumps(value))
    return "fresh.json"


async def test_a_refresh_swaps_the_data_under_the_old_key_and_keeps_the_page(tmp_path):
    store, slug, folder = _artifact(tmp_path)
    session = _session(tmp_path)
    outcome = await handle_update_artifact_data(
        session, {"slug": "Observability", "data_file": _data_file(tmp_path, NEW)})

    assert outcome.ok is True, outcome.content
    html = (folder / "index.html").read_text()
    # The page's read of window.ARTIFACT_DATA["data-…"] still finds the data.
    assert _script_json(html, observed_data.DATA_ID) == {KEY: NEW}
    assert observed_data.strip_binding(html) == observed_data.strip_binding(PAGE)
    assert json.loads((folder / "observed-data.json").read_text()) == NEW
    assert "2 records before, 3 now" in outcome.content
    assert "aggregates.p95_latency_ms" in outcome.content
    assert slug in session._artifacts_touched


async def test_a_later_rebuild_keeps_the_refreshed_data(tmp_path):
    store, slug, folder = _artifact(tmp_path)
    await handle_update_artifact_data(_session(tmp_path), {"slug": slug, "data_file": _data_file(tmp_path, NEW)})
    html = (folder / "index.html").read_text()

    # Without the hand-off the key no longer hashes the data, so a rebuild would drop it.
    assert observed_data.previous_data(html) == {}
    trusted = observed_data.read_handoff(folder)
    assert observed_data.previous_data(html, trusted) == {KEY: NEW}
    data, _ = observed_data.collect(None, html, trusted)
    assert data == {KEY: NEW}


async def test_data_that_drops_a_field_the_page_reads_is_refused(tmp_path):
    store, slug, folder = _artifact(tmp_path)
    broken = json.loads(json.dumps(NEW))
    del broken["aggregates"]["total_turns"]
    broken["aggregates"]["daily"][0]["turns"] = "140"
    outcome = await handle_update_artifact_data(
        _session(tmp_path), {"slug": slug, "data_file": _data_file(tmp_path, broken)})

    assert outcome.ok is False and outcome.reason == "shape_changed"
    assert "data.aggregates.total_turns is missing" in outcome.content
    assert "data.aggregates.daily[0].turns was number, is now string" in outcome.content
    assert (folder / "index.html").read_text() == PAGE


async def test_credentials_are_refused(tmp_path):
    store, slug, folder = _artifact(tmp_path)
    leaky = dict(NEW, source={"name": "PostHog", "queried_at": "x", "api_key": "phx_123"})
    outcome = await handle_update_artifact_data(
        _session(tmp_path), {"slug": slug, "data_file": _data_file(tmp_path, leaky)})
    assert outcome.ok is False and outcome.reason == "data_has_credentials"
    assert (folder / "index.html").read_text() == PAGE


async def test_a_failed_browser_check_puts_both_files_back(tmp_path, monkeypatch):
    store, slug, folder = _artifact(tmp_path)

    class Failing:
        async def check(self, ws, changed):
            return CheckResult(status="failed", channel="render",
                               findings=[Finding(kind="console", message="TypeError: x is undefined")])

    monkeypatch.setattr("anton.core.artifact_editor.checkers.select_checker", lambda *a, **k: Failing())
    session = _session(tmp_path)
    outcome = await handle_update_artifact_data(session, {"slug": slug, "data_file": _data_file(tmp_path, NEW)})

    assert outcome.ok is False and outcome.reason == "data_check_failed"
    assert "TypeError" in outcome.content
    assert (folder / "index.html").read_text() == PAGE
    assert json.loads((folder / "observed-data.json").read_text()) == OLD
    assert slug not in session._artifacts_touched


async def test_a_passed_check_is_recorded(tmp_path, monkeypatch):
    store, slug, folder = _artifact(tmp_path)

    class Passing:
        async def check(self, ws, changed):
            return CheckResult(status="passed", channel="render")

    monkeypatch.setattr("anton.core.artifact_editor.checkers.select_checker", lambda *a, **k: Passing())
    session = _session(tmp_path)
    outcome = await handle_update_artifact_data(session, {"slug": slug, "data_file": _data_file(tmp_path, NEW)})
    assert outcome.ok is True
    assert session._page_checks[PageKey(slug, "index.html")] == "passed"


async def test_a_page_without_embedded_data_is_sent_to_a_rebuild(tmp_path):
    store, slug, folder = _artifact(tmp_path, page="<!DOCTYPE html><html><head></head><body>42</body></html>")
    outcome = await handle_update_artifact_data(
        _session(tmp_path), {"slug": slug, "data_file": _data_file(tmp_path, NEW)})
    assert outcome.ok is False and outcome.reason == "no_embedded_data"
    assert "generate_artifact" in outcome.content


async def test_a_file_outside_the_project_is_refused(tmp_path):
    store, slug, folder = _artifact(tmp_path)
    outside = tmp_path.parent / f"{tmp_path.name}-outside.json"
    outside.write_text(json.dumps(NEW))
    try:
        outcome = await handle_update_artifact_data(
            _session(tmp_path), {"slug": slug, "data_file": str(outside)})
    finally:
        outside.unlink()
    assert outcome.ok is False and outcome.reason == "access_denied"


def test_shape_gaps_lets_nulls_empty_arrays_and_new_fields_through():
    assert shape_gaps({"a": None, "b": [], "c": 1}, {"a": "x", "b": [{"k": 1}], "c": 2.5, "d": True}) == []
    assert shape_gaps({"a": {"b": 1}}, {"a": [1]}) == ["data.a was object, is now array"]


def test_the_tool_is_offered_in_the_cloud():
    from anton.cloud_turn.session import CLOUD_TOOL_ALLOWLIST

    assert "update_artifact_data" in CLOUD_TOOL_ALLOWLIST


async def test_a_refresh_reindexes_new_places_and_preserves_page_code(tmp_path):
    from anton.core.tools.generate_artifact import places

    old = {"cities": [{"city": "Paris", "value": 1}]}
    new = {"cities": [{"city": "Tokyo", "value": 2}]}
    key = observed_data.identity(old)
    page = observed_data.bind(
        "<!DOCTYPE html><html><head></head><body><script>"
        "console.log(window.ARTIFACT_PLACES);</script></body></html>",
        {key: old}, places.index({key: old}), checks=True)
    store, slug, folder = _artifact(tmp_path, page=page)
    (folder / "observed-data.json").write_text(json.dumps(old))
    session = _session(tmp_path)
    outcome = await handle_update_artifact_data(
        session, {"slug": slug, "data_file": _data_file(tmp_path, new)})

    assert outcome.ok is True, outcome.content
    html = (folder / "index.html").read_text()
    refreshed_places = _script_json(html, observed_data.PLACES_ID)
    assert "Tokyo" in refreshed_places and "Paris" not in refreshed_places
    assert refreshed_places == places.index({key: new})
    assert _script_json(html, observed_data.CHECKS_ID) == {"doubleCounts": observed_data.double_counts({key: new})}
    assert observed_data.strip_binding(html) == observed_data.strip_binding(page)


@pytest.mark.parametrize("during_selection", [False, True])
@pytest.mark.parametrize("has_handoff", [False, True])
async def test_checker_exceptions_restore_both_files(tmp_path, monkeypatch, during_selection, has_handoff):
    store, slug, folder = _artifact(tmp_path)
    if not has_handoff:
        (folder / "observed-data.json").unlink()

    class Broken:
        async def check(self, ws, changed):
            raise RuntimeError("render service broke")

    def select(*args, **kwargs):
        if during_selection:
            raise RuntimeError("checker could not start")
        return Broken()

    monkeypatch.setattr("anton.core.artifact_editor.checkers.select_checker", select)
    session = _session(tmp_path)
    outcome = await handle_update_artifact_data(
        session, {"slug": slug, "data_file": _data_file(tmp_path, NEW)})
    assert outcome.ok is False and outcome.reason == "data_check_failed"
    assert (folder / "index.html").read_text() == PAGE
    if has_handoff:
        assert json.loads((folder / "observed-data.json").read_text()) == OLD
    else:
        assert not (folder / "observed-data.json").exists()
    assert slug not in session._artifacts_touched
    assert session._page_checks == {}


async def test_cancellation_during_check_restores_the_previous_data(tmp_path, monkeypatch):
    store, slug, folder = _artifact(tmp_path)

    class Cancelled:
        async def check(self, ws, changed):
            raise asyncio.CancelledError

    monkeypatch.setattr("anton.core.artifact_editor.checkers.select_checker", lambda *a, **k: Cancelled())
    session = _session(tmp_path)
    with pytest.raises(asyncio.CancelledError):
        await handle_update_artifact_data(session, {"slug": slug, "data_file": _data_file(tmp_path, NEW)})
    assert (folder / "index.html").read_text() == PAGE
    assert json.loads((folder / "observed-data.json").read_text()) == OLD
    assert slug not in session._artifacts_touched


@pytest.mark.parametrize(("old", "new"), [
    ([{"a": 1}], [{"a": 1}, {"b": 2}]),
    ([{"a": 1}], [{"a": 1}, {"a": "wrong type"}]),
    ([{"a": {"b": 1, "c": 2}}], [{"a": {"b": 3, "c": 4}}, {"a": {"b": 3}}]),
    ({"a": {"b": 1}}, {"a": None}),
    ({"a": [1]}, {"a": None}),
    ([{"a": 1}], [{"a": 1}, None]),
    ([[{"a": 1}]], [[{"a": 1}], [{"a": "wrong type"}]]),
])
def test_every_refreshed_row_keeps_the_structure_the_page_reads(old, new):
    assert shape_gaps(old, new)


async def test_an_invalid_later_row_leaves_both_files_unchanged(tmp_path):
    store, slug, folder = _artifact(tmp_path)
    broken = json.loads(json.dumps(NEW))
    del broken["aggregates"]["daily"][1]["turns"]
    session = _session(tmp_path)
    outcome = await handle_update_artifact_data(
        session, {"slug": slug, "data_file": _data_file(tmp_path, broken)})
    assert outcome.ok is False and outcome.reason == "shape_changed"
    assert "daily[1].turns is missing" in outcome.content
    assert (folder / "index.html").read_text() == PAGE
    assert json.loads((folder / "observed-data.json").read_text()) == OLD
    assert slug not in session._artifacts_touched


async def test_untrusted_text_is_embedded_as_data(tmp_path):
    store, slug, folder = _artifact(tmp_path)
    new = dict(NEW, label="</script><script>throw Error('injected')</script>")
    outcome = await handle_update_artifact_data(
        _session(tmp_path), {"slug": slug, "data_file": _data_file(tmp_path, new)})
    assert outcome.ok is True, outcome.content
    html = (folder / "index.html").read_text()
    assert new["label"] not in html
    assert _script_json(html, observed_data.DATA_ID) == {KEY: new}


async def test_cancellation_during_write_waits_before_restoring(tmp_path, monkeypatch):
    import threading
    from anton.core.artifact_editor.workspace import ArtifactWorkspace

    store, slug, folder = _artifact(tmp_path)
    original_commit = ArtifactWorkspace._commit
    started = asyncio.Event()
    release, finished = threading.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    calls = 0

    def blocked_commit(ws, changes):
        nonlocal calls
        calls += 1
        if calls == 1:
            loop.call_soon_threadsafe(started.set)
            try:
                assert release.wait(5), "test did not release the write"
                original_commit(ws, changes)
            finally:
                finished.set()
        else:
            original_commit(ws, changes)

    monkeypatch.setattr(ArtifactWorkspace, "_commit", blocked_commit)
    session = _session(tmp_path)
    task = asyncio.create_task(handle_update_artifact_data(
        session, {"slug": slug, "data_file": _data_file(tmp_path, NEW)}))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await asyncio.to_thread(finished.wait, 5)
    assert (folder / "index.html").read_text() == PAGE
    assert json.loads((folder / "observed-data.json").read_text()) == OLD
    assert slug not in session._artifacts_touched


def test_refresh_guidance_prefers_the_narrow_tool_and_keeps_generation_available():
    from anton.core.tools.update_artifact_data import UPDATE_ARTIFACT_DATA_TOOL

    assert "Prefer `update_artifact_data(slug, data_file)`" in UPDATE_ARTIFACT_DATA_TOOL.prompt
    assert "`generate_artifact` remains available on the existing slug for data" in UPDATE_ARTIFACT_DATA_TOOL.prompt
    assert "refreshes as well as broader rebuilds" in UPDATE_ARTIFACT_DATA_TOOL.prompt
    assert "generate_artifact remains available" in UPDATE_ARTIFACT_DATA_TOOL.description
