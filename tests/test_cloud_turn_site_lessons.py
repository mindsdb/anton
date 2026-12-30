"""Site lessons in a cloud turn: the request field, the read only mount, the
recording storage and the ``site_lessons`` event."""

from __future__ import annotations

import asyncio
import hashlib
import json

import pytest

from anton.cloud_turn.__main__ import stream_turn
from anton.cloud_turn.contract import TurnRequestV1
from anton.cloud_turn.session import _SITE_LESSONS_ROOT_ENV, drain_pending_site_lessons
from anton.cloud_turn.site_lessons import ReportedLessonStorage
from anton.core.browser.config import BrowserConfig, SiteLessonsConfig
from anton.core.llm.provider import StreamTextDelta
from tests.test_cloud_turn_session import _build

_ROUTER = {"base_url": "https://app.example.test/browser", "profile": "t-1"}
_STORED = "# Site lessons: shop.example\n\n## URL template\n\n## Paths\n\n## Pitfalls\n"


def _request(**fields) -> TurnRequestV1:
    return TurnRequestV1.from_json(json.dumps({"protocol_version": 1, "conversation_id": "c", "input": "hi", **fields}))


# ── the request field ────────────────────────────────────────────────────────


@pytest.mark.parametrize("sent, read", [
    ({"write": True}, {"write": True}),
    ({"write": False}, {"write": False}),
    ({"write": True, "dir": "/etc"}, {"write": True}),
    ({"write": "yes"}, None),
    ({}, None),
    (["write"], None),
    (None, None),
])
def test_the_field_is_read_only_as_a_dict_with_a_bool_write(sent, read):
    assert _request(site_lessons=sent).site_lessons == read


def test_an_absent_field_reads_as_none():
    assert _request().site_lessons is None


# ── the recording storage ────────────────────────────────────────────────────


def test_a_save_records_the_hash_of_the_text_it_was_built_from(tmp_path):
    (tmp_path / "shop.example.md").write_text(_STORED, encoding="utf-8")
    storage = ReportedLessonStorage(tmp_path)
    assert storage.load("shop.example") == _STORED
    assert storage.save("shop.example", "new", expected=_STORED) is True
    assert storage.drain() == [
        {"site": "shop.example", "text": "new", "base": hashlib.sha256(_STORED.encode()).hexdigest()},
    ]
    assert storage.drain() == []
    # The mount is never written.
    assert (tmp_path / "shop.example.md").read_text(encoding="utf-8") == _STORED


def test_a_site_with_no_file_has_a_null_base(tmp_path):
    storage = ReportedLessonStorage(tmp_path)
    assert storage.load("shop.example") is None
    storage.save("shop.example", "new", expected=None)
    assert storage.drain() == [{"site": "shop.example", "text": "new", "base": None}]
    assert list(tmp_path.iterdir()) == []


def test_a_load_after_a_save_reads_the_new_text_and_keeps_the_first_base(tmp_path):
    storage = ReportedLessonStorage(tmp_path)
    storage.save("shop.example", "first", expected=None)
    assert storage.load("shop.example") == "first"
    storage.save("shop.example", "second", expected="first")
    assert storage.drain() == [{"site": "shop.example", "text": "second", "base": None}]


# ── the session config ───────────────────────────────────────────────────────


def test_a_browser_turn_with_the_field_and_the_mount_reads_lessons(tmp_path, monkeypatch):
    lessons = tmp_path / "lessons"
    lessons.mkdir()
    monkeypatch.setenv(_SITE_LESSONS_ROOT_ENV, str(lessons))
    _, cfg = _build(tmp_path, monkeypatch, browser=BrowserConfig.from_dict(_ROUTER), site_lessons={"write": False})
    assert cfg.site_lessons.dir == lessons and cfg.site_lessons.write is False
    assert isinstance(cfg.site_lessons.storage, ReportedLessonStorage)


@pytest.mark.parametrize("browser, field, mounted", [
    (False, True, True),
    (True, False, True),
    (True, True, False),
])
def test_no_browser_no_field_or_no_mount_gives_no_lessons(tmp_path, monkeypatch, browser, field, mounted):
    lessons = tmp_path / "lessons"
    if mounted:
        lessons.mkdir()
    monkeypatch.setenv(_SITE_LESSONS_ROOT_ENV, str(lessons))
    _, cfg = _build(
        tmp_path, monkeypatch,
        browser=BrowserConfig.from_dict(_ROUTER) if browser else None,
        site_lessons={"write": True} if field else None,
    )
    assert cfg.site_lessons is None


def test_a_turn_that_may_not_write_drains_nothing(tmp_path):
    storage = ReportedLessonStorage(tmp_path)
    storage.save("shop.example", "new", expected=None)
    session = type("_S", (), {"_site_lessons_config": SiteLessonsConfig(dir=tmp_path, write=False, storage=storage)})()
    assert drain_pending_site_lessons(session) == []


# ── the event ────────────────────────────────────────────────────────────────


class _LessonSession:
    """A session whose lessons writer is still running when the turn ends."""

    def __init__(self, tmp_path, *, write=True) -> None:
        self._site_lessons_config = SiteLessonsConfig(dir=tmp_path, write=write, storage=ReportedLessonStorage(tmp_path))
        self._writer = None
        self.settled_with = None

    async def turn_stream(self, user_input, **kwargs):
        yield StreamTextDelta(text="ok")

        async def write():
            for _ in range(5):
                await asyncio.sleep(0)
            self._site_lessons_config.storage.save("shop.example", "new", expected=None)

        self._writer = asyncio.create_task(write())

    async def settle_site_lessons(self, timeout):
        self.settled_with = timeout
        await self._writer

    def close(self):
        pass


def _drive(session) -> list[dict]:
    events = []
    line = '{"protocol_version":1,"conversation_id":"c","input":"hi"}'
    asyncio.run(stream_turn(line, events.append, session_builder=lambda r: session))
    return events


def test_the_event_goes_out_after_the_writer_and_before_the_terminal(tmp_path):
    session = _LessonSession(tmp_path)
    events = _drive(session)
    assert events == [
        {"kind": "delta", "text": "ok"},
        {"kind": "site_lessons", "entries": [{"site": "shop.example", "text": "new", "base": None}]},
        {"kind": "turn_completed"},
    ]
    assert session.settled_with == 30.0


def test_a_turn_that_may_not_write_sends_no_event(tmp_path):
    events = _drive(_LessonSession(tmp_path, write=False))
    assert [e["kind"] for e in events] == ["delta", "turn_completed"]
