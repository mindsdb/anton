"""Tests for anton.memory.episodes — episodic memory system."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from anton.core.memory.episodes import Episode, EpisodicMemory
from anton.memory.manage import MemoryManage


@pytest.fixture()
def episodes_dir(tmp_path: Path) -> Path:
    return tmp_path / "episodes"


@pytest.fixture()
def em(episodes_dir: Path) -> EpisodicMemory:
    return EpisodicMemory(episodes_dir)


class TestStartSession:
    def test_creates_file(self, em: EpisodicMemory, episodes_dir: Path):
        sid = em.start_session()
        em.log_turn(1, "user", "hello")
        assert (episodes_dir / f"{sid}.jsonl").exists()

    def test_filename_format(self, em: EpisodicMemory):
        sid = em.start_session()
        # Format: YYYYMMDD_HHMMSS
        assert len(sid) == 15
        assert sid[8] == "_"

    def test_creates_dir(self, episodes_dir: Path):
        assert not episodes_dir.exists()
        em = EpisodicMemory(episodes_dir)
        em.start_session()
        assert episodes_dir.is_dir()


class TestLog:
    def test_appends_jsonl(self, em: EpisodicMemory, episodes_dir: Path):
        sid = em.start_session()
        ep = Episode(
            ts="2026-02-27T14:30:00",
            session=sid,
            turn=1,
            role="user",
            content="hello",
        )
        em.log(ep)
        path = episodes_dir / f"{sid}.jsonl"
        lines = path.read_text().strip().splitlines()
        assert len(lines) == 1
        data = json.loads(lines[0])
        assert data["content"] == "hello"
        assert data["role"] == "user"

    def test_multiple_episodes(self, em: EpisodicMemory, episodes_dir: Path):
        sid = em.start_session()
        for i in range(5):
            em.log(Episode(
                ts=f"2026-02-27T14:30:0{i}",
                session=sid,
                turn=i,
                role="user",
                content=f"msg {i}",
            ))
        path = episodes_dir / f"{sid}.jsonl"
        lines = path.read_text().strip().splitlines()
        assert len(lines) == 5

    def test_timestamp_preserved(self, em: EpisodicMemory, episodes_dir: Path):
        sid = em.start_session()
        ts = "2026-02-27T14:30:52"
        em.log(Episode(ts=ts, session=sid, turn=1, role="user", content="test"))
        path = episodes_dir / f"{sid}.jsonl"
        data = json.loads(path.read_text().strip())
        assert data["ts"] == ts

    def test_metadata(self, em: EpisodicMemory, episodes_dir: Path):
        sid = em.start_session()
        em.log(Episode(
            ts="2026-02-27T14:30:00",
            session=sid,
            turn=1,
            role="scratchpad",
            content="code",
            meta={"description": "Fetch data", "stdout": "ok"},
        ))
        path = episodes_dir / f"{sid}.jsonl"
        data = json.loads(path.read_text().strip())
        assert data["meta"]["description"] == "Fetch data"
        assert data["meta"]["stdout"] == "ok"

    def test_noop_on_error(self, em: EpisodicMemory, episodes_dir: Path):
        """log() should never raise."""
        sid = em.start_session()
        # Make the file path invalid
        em._file = Path("/nonexistent/dir/bad.jsonl")
        # Should not raise
        em.log(Episode(
            ts="2026-02-27T14:30:00",
            session=sid,
            turn=1,
            role="user",
            content="test",
        ))

    def test_noop_when_disabled(self, episodes_dir: Path):
        em = EpisodicMemory(episodes_dir, enabled=False)
        sid = em.start_session()
        em.log(Episode(
            ts="2026-02-27T14:30:00",
            session="test",
            turn=1,
            role="user",
            content="should not appear",
        ))
        path = episodes_dir / f"{sid}.jsonl"
        assert not path.exists()

class TestLogTurn:
    def test_convenience_method(self, em: EpisodicMemory, episodes_dir: Path):
        sid = em.start_session()
        em.log_turn(1, "user", "What's up?")
        path = episodes_dir / f"{sid}.jsonl"
        data = json.loads(path.read_text().strip())
        assert data["role"] == "user"
        assert data["content"] == "What's up?"
        assert data["turn"] == 1

    def test_kwargs_as_meta(self, em: EpisodicMemory, episodes_dir: Path):
        sid = em.start_session()
        em.log_turn(2, "tool_call", "scratchpad input", tool="scratchpad")
        path = episodes_dir / f"{sid}.jsonl"
        data = json.loads(path.read_text().strip())
        assert data["meta"]["tool"] == "scratchpad"

    def test_tool_call_truncation(self, em: EpisodicMemory, episodes_dir: Path):
        em.start_session()
        long_content = "x" * 5000
        em.log_turn(1, "tool_call", long_content)
        result = em.recall_formatted("x" * 10)
        # full content stored, but recall_formatted truncates to 2000
        line = result.splitlines()[0]
        content_part = line.split(") ", 1)[1]
        assert len(content_part) == 2000

    def test_tool_result_truncation(self, em: EpisodicMemory, episodes_dir: Path):
        em.start_session()
        long_content = "x" * 5000
        em.log_turn(1, "tool_result", long_content)
        result = em.recall_formatted("x" * 10)
        line = result.splitlines()[0]
        content_part = line.split(") ", 1)[1]
        assert len(content_part) == 2000


class TestRecall:
    def _populate(self, em: EpisodicMemory, messages: list[str]) -> str:
        sid = em.start_session()
        for i, msg in enumerate(messages):
            em.log(Episode(
                ts=f"2026-02-27T14:30:{i:02d}",
                session=sid,
                turn=i,
                role="user",
                content=msg,
            ))
        return sid

    def test_finds_matches(self, em: EpisodicMemory):
        self._populate(em, ["hello world", "goodbye world", "hello again"])
        results = em.recall("hello")
        assert len(results) == 2
        assert all("hello" in r.content.lower() for r in results)

    def test_case_insensitive(self, em: EpisodicMemory):
        self._populate(em, ["Hello World", "HELLO AGAIN"])
        results = em.recall("hello")
        assert len(results) == 2

    def test_max_results(self, em: EpisodicMemory):
        self._populate(em, [f"hello {i}" for i in range(30)])
        results = em.recall("hello", max_results=5)
        assert len(results) == 5

    def test_days_back(self, em: EpisodicMemory, episodes_dir: Path):
        # Create a "recent" session
        self._populate(em, ["recent bitcoin talk"])
        # Create an "old" session by writing a file with old timestamp name
        old_file = episodes_dir / "20200101_120000.jsonl"
        old_ep = Episode(
            ts="2020-01-01T12:00:00",
            session="20200101_120000",
            turn=1,
            role="user",
            content="old bitcoin talk",
        )
        old_file.write_text(json.dumps({"ts": old_ep.ts, "session": old_ep.session,
                                         "turn": old_ep.turn, "role": old_ep.role,
                                         "content": old_ep.content, "meta": {}}) + "\n")
        # Search with days_back=30 — should only find recent
        results = em.recall("bitcoin", days_back=30)
        assert len(results) == 1
        assert "recent" in results[0].content

    def test_no_matches(self, em: EpisodicMemory):
        self._populate(em, ["hello world"])
        results = em.recall("nonexistent")
        assert results == []

    def test_newest_first(self, em: EpisodicMemory):
        self._populate(em, ["first message", "second message", "third message"])
        results = em.recall("message")
        # newest first means last logged comes first
        assert "third" in results[0].content
        assert "first" in results[-1].content

    def test_empty_dir(self, episodes_dir: Path):
        em = EpisodicMemory(episodes_dir)
        # Don't start a session — dir doesn't exist
        results = em.recall("anything")
        assert results == []


class TestRecallFormatted:
    def test_formatted_string(self, em: EpisodicMemory):
        sid = em.start_session()
        em.log(Episode(
            ts="2026-02-27T14:30:00",
            session=sid,
            turn=1,
            role="user",
            content="bitcoin price check",
        ))
        result = em.recall_formatted("bitcoin")
        assert "bitcoin" in result
        assert "2026-02-27" in result

    def test_no_matches(self, em: EpisodicMemory):
        em.start_session()
        result = em.recall_formatted("nonexistent")
        assert "No episodes found" in result

    def test_includes_timestamps(self, em: EpisodicMemory):
        sid = em.start_session()
        em.log(Episode(
            ts="2026-02-27T14:30:52",
            session=sid,
            turn=1,
            role="user",
            content="test message",
        ))
        result = em.recall_formatted("test")
        assert "2026-02-27T14:30:52" in result


class TestSessionCount:
    def test_counts_files(self, em: EpisodicMemory):
        em.start_session()
        em.log_turn(1, "user", "hello")
        # Create additional fake session files
        em._dir.mkdir(parents=True, exist_ok=True)
        (em._dir / "20260101_120000.jsonl").touch()
        (em._dir / "20260102_120000.jsonl").touch()
        assert em.session_count() == 3  # 1 real + 2 fake

    def test_empty_zero(self, episodes_dir: Path):
        em = EpisodicMemory(episodes_dir)
        assert em.session_count() == 0


class TestDisabled:
    def test_log_noop(self, episodes_dir: Path):
        em = EpisodicMemory(episodes_dir, enabled=False)
        em.start_session()
        em.log_turn(1, "user", "should not log")
        path = em._file
        assert not path.exists()

    def test_recall_empty(self, episodes_dir: Path):
        em = EpisodicMemory(episodes_dir, enabled=False)
        # No dir created
        results = em.recall("anything")
        assert results == []

    def test_runtime_toggle(self, em: EpisodicMemory, episodes_dir: Path):
        sid = em.start_session()
        em.log_turn(1, "user", "message one")

        # Disable at runtime
        em.enabled = False
        em.log_turn(2, "user", "message two")

        # Re-enable
        em.enabled = True
        em.log_turn(3, "user", "message three")

        path = episodes_dir / f"{sid}.jsonl"
        lines = path.read_text().strip().splitlines()
        assert len(lines) == 2  # only messages 1 and 3


class TestWorkspaceIsolation:
    def test_recall_isolated_across_workspaces(self, tmp_path: Path):
        """Episodes logged in workspace A must not appear in workspace B's recall."""
        em_a = EpisodicMemory(tmp_path / "project_a" / ".anton" / "episodes")
        em_b = EpisodicMemory(tmp_path / "project_b" / ".anton" / "episodes")

        em_a.start_session()
        em_a.log_turn(1, "user", "secret project A data")

        assert em_b.recall("secret") == []


class TestDeleteFromTheMemoryCommand:
    async def test_rewrites_the_session_history_and_moves_its_generation(self, em: EpisodicMemory):
        em.start_session()
        em.log_turn(1, "user", "hello")
        em.log_turn(1, "assistant", "hi")
        rebuilt = [{"role": "user", "content": "rebuilt"}]
        history_store = MagicMock()
        history_store.rebuild_from_episodic.return_value = rebuilt
        manage = MemoryManage(MagicMock(), MagicMock(), None, episodic=em, history_store=history_store)
        history = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
        manage.session = SimpleNamespace(_history=history, history_generation=0)
        await manage.episodes("delete", "1")
        assert manage.session._history is history and history == rebuilt
        assert manage.session.history_generation == 1


def _write_raw(path: Path, records: list[dict], newline: str = "\n") -> None:
    """Write session lines the way log() does (ensure_ascii=False)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, ensure_ascii=False) + newline for r in records)
    path.write_bytes(data.encode("utf-8"))


def _rec(ts: object, session: str, turn: int, content: str, role: str = "user") -> dict:
    return {"ts": ts, "session": session, "turn": turn, "role": role, "content": content, "meta": {}}


def _session_started(days_ago: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days_ago)).strftime("%Y%m%d_%H%M%S")


class TestRecallDaysBackPerMessage:
    def test_resumed_session_finds_todays_message(self, episodes_dir: Path):
        sid = _session_started(10)
        started = datetime.strptime(sid, "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)
        _write_raw(episodes_dir / f"{sid}.jsonl", [_rec(started.isoformat(), sid, 1, "old kiwi note")])
        em = EpisodicMemory(episodes_dir)
        em.resume_session(sid)
        em.log_turn(2, "user", "fresh kiwi note")

        assert [r.content for r in em.recall("kiwi", days_back=7)] == ["fresh kiwi note"]
        assert [r.content for r in em.recall("kiwi")] == ["fresh kiwi note", "old kiwi note"]

    @pytest.mark.parametrize("suffix,shift", [("Z", 0), ("+00:00", 0), ("", 0), ("+05:30", 330)])
    def test_timestamp_formats_count_as_recent(self, episodes_dir: Path, suffix: str, shift: int):
        sid = _session_started(10)
        local = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(minutes=shift)
        _write_raw(episodes_dir / f"{sid}.jsonl", [_rec(local.isoformat() + suffix, sid, 1, "plum")])
        em = EpisodicMemory(episodes_dir)
        assert [r.content for r in em.recall("plum", days_back=7)] == ["plum"]

    @pytest.mark.parametrize("ts", [None, 12345, "", "not a date", "2026-13-45T99:99:99", ["x"]])
    def test_unusable_timestamp_falls_back_to_file_name(self, episodes_dir: Path, ts: object):
        old = _session_started(10)
        new = _session_started(1)
        _write_raw(episodes_dir / f"{old}.jsonl", [_rec(ts, old, 1, "pear in old")])
        _write_raw(episodes_dir / f"{new}.jsonl", [_rec(ts, new, 1, "pear in new")])
        em = EpisodicMemory(episodes_dir)
        assert [r.content for r in em.recall("pear", days_back=7)] == ["pear in new"]
        assert [r.content for r in em.recall("pear")] == ["pear in new", "pear in old"]

    def test_unusable_timestamp_and_file_name_is_kept(self, episodes_dir: Path):
        _write_raw(episodes_dir / "notes.jsonl", [_rec("garbage", "notes", 1, "fig")])
        em = EpisodicMemory(episodes_dir)
        assert [r.content for r in em.recall("fig", days_back=7)] == ["fig"]


SEPARATORS = [chr(0x85), chr(0x2028), chr(0x2029)]


class TestUnicodeLineSeparators:
    @pytest.mark.parametrize("sep", SEPARATORS)
    def test_logged_entry_round_trips(self, em: EpisodicMemory, sep: str):
        em.start_session()
        text = f"pasted{sep}from a web page"
        em.log_turn(1, "user", text)
        em.log_turn(1, "assistant", "ok")

        assert [r.content for r in em.recall("pasted")] == [text, "ok"]
        assert [r.content for r in em.get_items()] == [text, "ok"]
        assert [r.content for r in em.get_conversation()] == [text, "ok"]

    @pytest.mark.parametrize("sep", SEPARATORS)
    def test_delete_removes_entry_from_file(self, em: EpisodicMemory, episodes_dir: Path, sep: str):
        sid = em.start_session()
        em.log_turn(1, "user", "keep me")
        em.log_turn(2, "user", f"drop{sep}me")
        em.log_turn(3, "user", "keep me too")

        assert em.del_episode_entry(2) is True

        raw = (episodes_dir / f"{sid}.jsonl").read_text(encoding="utf-8")
        assert sep not in raw
        assert [r.content for r in em.get_items()] == ["keep me", "keep me too"]

    @pytest.mark.parametrize("newline", ["\n", "\r\n"])
    def test_existing_files_are_read(self, episodes_dir: Path, newline: str):
        sid = "20261201_120000"
        text = "a" + "b".join(SEPARATORS)
        _write_raw(
            episodes_dir / f"{sid}.jsonl",
            [_rec("2026-12-01T12:00:00", sid, 1, text), _rec("2026-12-01T12:00:01", sid, 2, "plain")],
            newline=newline,
        )
        em = EpisodicMemory(episodes_dir)
        em.resume_session(sid)
        assert [r.content for r in em.recall(text)] == [text]
        assert [r.content for r in em.get_items()] == [text, "plain"]
        assert em.del_episode_entry(2) is True
        assert [r.content for r in em.get_items()] == [text]

