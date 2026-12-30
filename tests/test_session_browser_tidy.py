"""The browser is tidied on close only after a turn that ended normally and used it."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import anton.core.browser.tool as browser_tool
from anton.core.llm.provider import ProviderAuthError
from anton.core.session import ChatSession, ChatSessionConfig
from tests.conftest import make_mock_llm


@pytest.fixture()
def workspace():
    base = Path(__file__).resolve().parents[1] / ".pytest-workspace"
    base.mkdir(parents=True, exist_ok=True)
    return MagicMock(base=base)


@pytest.fixture()
def tidied(monkeypatch):
    """Whether close() found the latest turn worth tidying after."""
    seen: list[bool] = []

    async def tidy_after_turn(session):
        seen.append(session._tidy_browser)

    monkeypatch.setattr(browser_tool, "tidy_after_turn", tidy_after_turn)
    return seen


def _session(workspace, mock_llm, *, used=True) -> ChatSession:
    session = ChatSession(ChatSessionConfig(llm_client=mock_llm, workspace=workspace))
    session._browser_state = SimpleNamespace(used=used, aclose=AsyncMock())
    return session


async def _turn(session: ChatSession) -> None:
    try:
        async for _ in session.turn_stream("find the cheapest flight"):
            pass
    finally:
        await session.close()


async def test_a_completed_turn_that_used_the_browser_is_tidied(workspace, tidied):
    session = _session(workspace, make_mock_llm())
    await _turn(session)
    assert tidied == [True]
    assert session._browser_state.used is False


async def test_a_completed_turn_without_the_browser_is_not(workspace, tidied):
    await _turn(_session(workspace, make_mock_llm(), used=False))
    assert tidied == [False]


def _raising(exc):
    def plan_stream(**kwargs):
        raise exc
    return plan_stream


async def test_a_failed_turn_is_not_tidied(workspace, tidied):
    mock_llm = make_mock_llm()
    mock_llm.plan_stream = _raising(ProviderAuthError("Invalid API key"))
    with pytest.raises(ProviderAuthError):
        await _turn(_session(workspace, mock_llm))
    assert tidied == [False]


async def test_a_cancelled_turn_is_not_tidied(workspace, tidied):
    mock_llm = make_mock_llm()
    mock_llm.plan_stream = _raising(asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        await _turn(_session(workspace, mock_llm))
    assert tidied == [False]


async def test_a_turn_stopped_at_the_round_cap_is_not_tidied(workspace, tidied, monkeypatch):
    # A paused turn's last user text is anton's own "Pause here" note: Jev would read it as the task.
    from tests.test_turn_ended_event import _round_cap

    monkeypatch.setenv("ANTON_VERIFY_MIN_TOOL_ROUNDS", "1")
    session = _round_cap(workspace)
    session._browser_state = SimpleNamespace(used=True, aclose=AsyncMock())
    await _turn(session)
    assert tidied == [False]


# ── the site lessons job ───────────────────────────────────────────────────


def _learning_session(workspace, mock_llm, tmp_path, storage=None) -> ChatSession:
    from anton.core.browser.config import SiteLessonsConfig
    from anton.core.browser.step_log import StepRecord

    session = ChatSession(ChatSessionConfig(llm_client=mock_llm, workspace=workspace))
    session._browser_state = SimpleNamespace(
        used=True, aclose=AsyncMock(), site_lessons=SiteLessonsConfig(dir=tmp_path, storage=storage),
        step_log=[StepRecord(action="click", url_before="https://a.example/", url_after="https://a.example/b")],
        lesson_sites_shown={"a.example"}, run_inputs=[("city", "Rome")],
    )
    return session


async def test_a_turn_that_used_the_browser_leaves_its_steps_for_the_lessons(workspace, tidied, tmp_path, monkeypatch):
    import anton.core.session as session_module

    jobs = []

    async def writer(job, storage, llm):
        jobs.append(job)

    monkeypatch.setattr(session_module, "write_site_lessons", writer)
    session = _learning_session(workspace, make_mock_llm(), tmp_path)
    await _turn(session)
    await asyncio.sleep(0)
    [job] = jobs
    assert [s.url_after for s in job.steps] == ["https://a.example/b"]
    assert [text.startswith("[") for text in job.user_texts] == [False]
    assert [text.endswith("find the cheapest flight") for text in job.user_texts] == [True]
    assert job.config.dir == tmp_path and job.run_inputs == [("city", "Rome")]
    # The next turn starts with a clean log and shows every site's lessons again.
    assert session._browser_state.step_log == [] and session._browser_state.lesson_sites_shown == set()
    assert session._browser_state.run_inputs == []


async def test_a_turn_that_raised_leaves_no_lessons_job(workspace, tidied, tmp_path):
    mock_llm = make_mock_llm()
    mock_llm.plan_stream = _raising(ProviderAuthError("Invalid API key"))
    session = _learning_session(workspace, mock_llm, tmp_path)
    with pytest.raises(ProviderAuthError):
        await _turn(session)
    assert session._site_lessons_job is None
    assert session._browser_state.step_log == []


async def test_a_stopped_turn_still_learns(workspace, tidied, tmp_path, monkeypatch):
    import anton.core.session as session_module

    jobs = []

    async def writer(job, storage, llm):
        jobs.append(job)

    monkeypatch.setattr(session_module, "write_site_lessons", writer)
    mock_llm = make_mock_llm()
    mock_llm.plan_stream = _raising(asyncio.CancelledError())
    session = _learning_session(workspace, mock_llm, tmp_path)
    with pytest.raises(asyncio.CancelledError):
        await _turn(session)
    await asyncio.sleep(0)
    assert [s.url_after for job in jobs for s in job.steps] == ["https://a.example/b"]
    assert session._site_lessons_job is None and session._browser_state.step_log == []


async def test_the_writer_gets_the_hosts_own_storage_else_files(workspace, tidied, tmp_path, monkeypatch):
    import anton.core.session as session_module
    from anton.core.browser.lesson_store import FileLessonStorage

    storages = []

    async def writer(job, storage, llm):
        storages.append(storage)

    monkeypatch.setattr(session_module, "write_site_lessons", writer)
    own = object()
    await _turn(_learning_session(workspace, make_mock_llm(), tmp_path, storage=own))
    await _turn(_learning_session(workspace, make_mock_llm(), tmp_path))
    await asyncio.sleep(0)
    assert storages[0] is own and isinstance(storages[1], FileLessonStorage)


async def test_settle_waits_for_the_lessons_writer(workspace, tidied, tmp_path, monkeypatch):
    import anton.core.session as session_module

    done = []

    async def writer(job, storage, llm):
        await asyncio.sleep(0.01)
        done.append(job)

    monkeypatch.setattr(session_module, "write_site_lessons", writer)
    session = _learning_session(workspace, make_mock_llm(), tmp_path)
    await _turn(session)
    assert done == []
    await session.settle_site_lessons(5)
    assert len(done) == 1
    await session.settle_site_lessons(5)  # nothing left to wait for


async def test_settle_cancels_a_writer_past_its_timeout(workspace, tidied, tmp_path, monkeypatch):
    import anton.core.session as session_module

    cancelled = []

    async def writer(job, storage, llm):
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    monkeypatch.setattr(session_module, "write_site_lessons", writer)
    session = _learning_session(workspace, make_mock_llm(), tmp_path)
    await _turn(session)
    await session.settle_site_lessons(0.01)
    assert cancelled == [True]


def test_lesson_user_texts_leave_out_notes_and_keep_a_summarys_goal():
    from anton.core.session import _COMPACTED_MARKER, _NOTE_PREFIXES, lesson_user_texts

    history = [
        {"role": "user", "content": f"{_COMPACTED_MARKER}\n## Goal\nFind a cheap hotel.\n## Completed\n- Opened the Filters panel."},
        {"role": "user", "content": f"{_NOTE_PREFIXES[0]} keep going"},
        {"role": "user", "content": "next week please"},
    ]
    assert lesson_user_texts(history) == ["Find a cheap hotel.", "next week please"]
