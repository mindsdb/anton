"""Tests for anton.memory.history_store.HistoryStore."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from anton.memory.history_store import HistoryStore, format_local_time


@pytest.fixture
def store(tmp_path: Path) -> HistoryStore:
    return HistoryStore(tmp_path)


@pytest.fixture
def episodes_dir(tmp_path: Path) -> Path:
    return tmp_path


def test_save_load_roundtrip(store: HistoryStore, episodes_dir: Path) -> None:
    history = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
    ]
    store.save("20260301_120000", history)
    loaded = store.load("20260301_120000")
    assert loaded == history


def test_save_overwrites(store: HistoryStore) -> None:
    store.save("20260301_120000", [{"role": "user", "content": "v1"}])
    store.save("20260301_120000", [{"role": "user", "content": "v2"}])
    loaded = store.load("20260301_120000")
    assert loaded == [{"role": "user", "content": "v2"}]


def test_load_missing_returns_none(store: HistoryStore) -> None:
    assert store.load("nonexistent") is None


def test_load_corrupt_json_returns_none(store: HistoryStore, episodes_dir: Path) -> None:
    path = episodes_dir / "20260301_120000_history.json"
    path.write_text("not valid json {{{", encoding="utf-8")
    assert store.load("20260301_120000") is None


def test_load_non_list_returns_none(store: HistoryStore, episodes_dir: Path) -> None:
    path = episodes_dir / "20260301_120000_history.json"
    path.write_text('{"not": "a list"}', encoding="utf-8")
    assert store.load("20260301_120000") is None


def test_list_sessions_newest_first(store: HistoryStore) -> None:
    store.save("20260301_100000", [
        {"role": "user", "content": "first session"},
        {"role": "assistant", "content": "reply"},
    ])
    store.save("20260302_100000", [
        {"role": "user", "content": "second session"},
        {"role": "assistant", "content": "reply"},
    ])

    sessions = store.list_sessions()
    assert len(sessions) == 2
    assert sessions[0]["session_id"] == "20260302_100000"
    assert sessions[1]["session_id"] == "20260301_100000"


def test_list_sessions_preview_extraction(store: HistoryStore) -> None:
    store.save("20260301_100000", [
        {"role": "user", "content": "What is the meaning of life?"},
        {"role": "assistant", "content": "42"},
    ])

    sessions = store.list_sessions()
    assert sessions[0]["preview"] == "What is the meaning of life?"


def test_list_sessions_preview_truncated(store: HistoryStore) -> None:
    long_msg = "x" * 100
    store.save("20260301_100000", [
        {"role": "user", "content": long_msg},
        {"role": "assistant", "content": "ok"},
    ])

    sessions = store.list_sessions()
    assert len(sessions[0]["preview"]) == 60  # 57 + "..."
    assert sessions[0]["preview"].endswith("...")


def test_list_sessions_skips_empty(store: HistoryStore, episodes_dir: Path) -> None:
    # Empty list
    store.save("20260301_100000", [])
    # No user turns
    store.save("20260301_110000", [{"role": "assistant", "content": "monologue"}])

    sessions = store.list_sessions()
    assert len(sessions) == 0


def test_list_sessions_skips_corrupt(store: HistoryStore, episodes_dir: Path) -> None:
    # Valid session
    store.save("20260301_100000", [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ])
    # Corrupt file
    corrupt = episodes_dir / "20260301_110000_history.json"
    corrupt.write_text("broken!", encoding="utf-8")

    sessions = store.list_sessions()
    assert len(sessions) == 1
    assert sessions[0]["session_id"] == "20260301_100000"


def test_list_sessions_limit(store: HistoryStore) -> None:
    for i in range(5):
        store.save(f"20260301_10000{i}", [
            {"role": "user", "content": f"msg {i}"},
            {"role": "assistant", "content": "ok"},
        ])

    sessions = store.list_sessions(limit=3)
    assert len(sessions) == 3


def test_list_sessions_turn_count(store: HistoryStore) -> None:
    store.save("20260301_100000", [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
    ])

    sessions = store.list_sessions()
    assert sessions[0]["turns"] == 2


def test_list_sessions_date_format(store: HistoryStore) -> None:
    store.save("20260301_143052", [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ])

    sessions = store.list_sessions()
    # The id is UTC; the listing shows local time.
    expected = format_local_time(datetime(2026, 3, 1, 14, 30, 52, tzinfo=timezone.utc))
    assert sessions[0]["date"] == expected


def test_list_sessions_multimodal_preview(store: HistoryStore) -> None:
    store.save("20260301_100000", [
        {"role": "user", "content": [
            {"type": "text", "text": "describe this image"},
            {"type": "image", "source": {"data": "..."}},
        ]},
        {"role": "assistant", "content": "I see a cat"},
    ])

    sessions = store.list_sessions()
    assert sessions[0]["preview"] == "describe this image"


def test_list_sessions_no_dir(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "nonexistent")
    assert store.list_sessions() == []


def test_save_never_raises(tmp_path: Path) -> None:
    # Read-only directory — save should not raise
    store = HistoryStore(tmp_path / "no" / "such" / "deep" / "path")
    # This would fail if save tried to create dirs and something went wrong,
    # but it should silently succeed or fail without raising
    store.save("20260301_100000", [{"role": "user", "content": "test"}])


class TestWorkspaceIsolation:
    def test_sessions_isolated_across_workspaces(self, tmp_path: Path) -> None:
        """Sessions saved in workspace A must not appear in workspace B's history."""
        store_a = HistoryStore(tmp_path / "project_a" / ".anton" / "episodes")
        store_b = HistoryStore(tmp_path / "project_b" / ".anton" / "episodes")

        store_a.save("20260330_120000", [{"role": "user", "content": "project A session"}])

        assert store_b.list_sessions() == []
        sessions_a = store_a.list_sessions()
        assert len(sessions_a) == 1
        assert sessions_a[0]["preview"] == "project A session"


def test_get_session_describes_one_session(store: HistoryStore, episodes_dir: Path) -> None:
    store.save("20260301_143052", [
        {"role": "user", "content": "  first\n  question  "},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "second"},
    ])
    os.utime(episodes_dir / "20260301_143052_history.json", (1_772_400_000, 1_772_400_000))

    info = store.get_session("20260301_143052")

    assert info is not None
    assert info["session_id"] == "20260301_143052"
    assert info["date"] == format_local_time(datetime(2026, 3, 1, 14, 30, 52, tzinfo=timezone.utc))
    assert info["last_at"] == datetime.fromtimestamp(1_772_400_000, tz=timezone.utc)
    assert info["turns"] == 2
    assert info["first_message"] == "first question"


def test_get_session_missing_or_without_turns(store: HistoryStore) -> None:
    store.save("20260301_100000", [{"role": "assistant", "content": "only reply"}])
    assert store.get_session("20260301_100000") is None
    assert store.get_session("20990101_000000") is None


@pytest.mark.parametrize("session_id", ["../20260301_100000", "a/b", "", "x.json"])
def test_get_session_rejects_ids_that_are_not_plain_tokens(
    store: HistoryStore, session_id: str
) -> None:
    store.save("20260301_100000", [{"role": "user", "content": "hi"}])
    assert store.get_session(session_id) is None


def test_count_sessions(store: HistoryStore, tmp_path: Path) -> None:
    assert HistoryStore(tmp_path / "nonexistent").count_sessions() == 0
    for i in range(3):
        store.save(f"20260301_10000{i}", [{"role": "user", "content": "hi"}])
    assert store.count_sessions() == 3


def test_first_message_drops_the_send_time_stamp(store: HistoryStore) -> None:
    store.save("20260301_100000", [
        {"role": "user", "content": "[2026-03-01 10:00] load sales.csv"},
        {"role": "assistant", "content": "ok"},
    ])

    assert store.get_session("20260301_100000")["first_message"] == "load sales.csv"
    assert store.list_sessions()[0]["preview"] == "load sales.csv"


def _log_user_inputs(episodes_dir: Path, session_id: str, inputs: list[str]) -> None:
    from dataclasses import asdict

    from anton.core.memory.episodes import Episode

    lines = []
    for turn, text in enumerate(inputs, 1):
        for role, content in (("user", text), ("tool_result", "rows: 10")):
            episode = Episode(ts="2026-03-01T10:00:00+00:00", session=session_id,
                              turn=turn, role=role, content=content)
            lines.append(json.dumps(asdict(episode), ensure_ascii=False))
    (episodes_dir / f"{session_id}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_compacted_session_takes_task_and_turns_from_the_episodic_log(
    store: HistoryStore, episodes_dir: Path
) -> None:
    # After compaction the history starts with a summary, and completion-check
    # notes are stored as user messages; neither is something the person typed.
    store.save("20260301_100000", [
        {"role": "user", "content": "[COMPACTED CONTEXT — REFERENCE ONLY]\nCompacted record"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "[2026-03-01 11:00] now chart it"},
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "[Automatic completion check, not written by the user] go on"},
    ])
    _log_user_inputs(episodes_dir, "20260301_100000",
                     ["load sales.csv", "clean it", "now chart it"])

    info = store.get_session("20260301_100000")

    assert info["first_message"] == "load sales.csv"
    assert info["turns"] == 3


def test_without_an_episodic_log_the_history_is_used(store: HistoryStore) -> None:
    store.save("20260301_100000", [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
    ])

    info = store.get_session("20260301_100000")

    assert info["first_message"] == "q1"
    assert info["turns"] == 2


def test_pasted_image_first_takes_the_text_from_the_history(
    store: HistoryStore, episodes_dir: Path
) -> None:
    # Clipboard input puts the image block first; its repr in the log is cut
    # at 2000 characters, long before the text block.
    blocks = [
        {"type": "image", "source": {"type": "base64", "data": "A" * 3000}},
        {"type": "text", "text": "what is on this chart?"},
    ]
    store.save("20260301_100000", [{"role": "user", "content": blocks}])
    _log_user_inputs(episodes_dir, "20260301_100000", [str(blocks)[:2000], "next"])

    info = store.get_session("20260301_100000")

    assert info["first_message"] == "what is on this chart?"
    assert info["turns"] == 2


def test_compacted_session_that_started_with_an_image_has_no_task(
    store: HistoryStore, episodes_dir: Path
) -> None:
    blocks = [{"type": "image", "source": {"data": "A" * 3000}}, {"type": "text", "text": "x"}]
    store.save("20260301_100000", [
        {"role": "user", "content": "[COMPACTED CONTEXT — REFERENCE ONLY]\nCompacted record"},
    ])
    _log_user_inputs(episodes_dir, "20260301_100000", [str(blocks)[:2000]])

    assert store.get_session("20260301_100000")["first_message"] == ""


_PNG = {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo"}


@pytest.mark.parametrize("blocks", [
    [{"type": "text", "text": "see this"}, {"type": "image", "source": _PNG}],
    [{"type": "image", "source": _PNG}, {"type": "text", "text": "a small image"}],
    [{"type": "document", "source": {"type": "base64", "data": "JVBERi0"}}, {"type": "text", "text": "sum it"}],
    [{"type": "text", "text": "a long paste " * 300}, {"type": "image", "source": _PNG}],
], ids=["text-first", "small-image", "document", "cut-text-first"])
def test_compacted_session_from_an_older_log_never_shows_its_blocks(
    store: HistoryStore, episodes_dir: Path, blocks: list[dict]
) -> None:
    from anton.core.session import _COMPACTED_MARKER

    store.save("20260301_100000", [{"role": "user", "content": f"{_COMPACTED_MARKER}\nCompacted record"}])
    _log_user_inputs(episodes_dir, "20260301_100000", [str(blocks)[:2000]])

    assert store.get_session("20260301_100000")["first_message"] == ""


async def test_a_turn_with_block_input_logs_its_text_for_the_session_list(
    store: HistoryStore, episodes_dir: Path
) -> None:
    from unittest.mock import MagicMock

    from tests.test_turn_cost_terminals import _stub_tools, _verdict_llm

    from anton.core.memory.episodes import EpisodicMemory
    from anton.core.session import _COMPACTED_MARKER, ChatSession, ChatSessionConfig

    episodic = EpisodicMemory(episodes_dir)
    session_id = episodic.start_session()
    session = ChatSession(ChatSessionConfig(
        llm_client=_verdict_llm("COMPLETE"), workspace=MagicMock(base=episodes_dir), episodic=episodic,
    ))
    _stub_tools(session)
    blocks = [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "A" * 3000}},
        {"type": "text", "text": "what is on this chart?"},
    ]
    async for _ in session.turn_stream(blocks):
        pass
    # Compaction leaves only the log to say what the session started with.
    store.save(session_id, [{"role": "user", "content": f"{_COMPACTED_MARKER}\nCompacted record"}])

    assert store.get_session(session_id)["first_message"] == "what is on this chart?"


def test_compacted_session_from_an_older_log_keeps_a_typed_array(
    store: HistoryStore, episodes_dir: Path
) -> None:
    from anton.core.session import _COMPACTED_MARKER

    typed = '[{"id": 1, "name": "a"}]'
    store.save("20260301_100000", [{"role": "user", "content": f"{_COMPACTED_MARKER}\nCompacted record"}])
    _log_user_inputs(episodes_dir, "20260301_100000", [typed])

    assert store.get_session("20260301_100000")["first_message"] == typed


@pytest.mark.parametrize("typed", [
    '[{"id": 1, "name": "a"}]', "[{'type': 'text', 'text': 'literal'}]", "[2026-03-01 10:01] typed",
])
def test_typed_opening_stays_text(store: HistoryStore, episodes_dir: Path, typed: str) -> None:
    store.save("20260301_100000", [{"role": "user", "content": f"[2026-03-01 10:00] {typed}"}])
    _log_user_inputs(episodes_dir, "20260301_100000", [typed])

    assert store.get_session("20260301_100000")["first_message"] == typed


def test_torn_episodic_log_falls_back_to_the_history(
    store: HistoryStore, episodes_dir: Path
) -> None:
    store.save("20260301_100000", [{"role": "user", "content": "q1"}])
    _log_user_inputs(episodes_dir, "20260301_100000", ["q1", "q2"])
    log = episodes_dir / "20260301_100000.jsonl"
    # A write killed mid-character leaves invalid UTF-8; a stray non-object line.
    log.write_bytes(log.read_bytes() + b'[1]\n{"role": "user", "content": "\xd0')

    sessions = store.list_sessions()

    assert sessions[0]["first_message"] == "q1"
    assert sessions[0]["turns"] == 1


def test_list_sessions_orders_by_last_activity(store: HistoryStore, episodes_dir: Path) -> None:
    store.save("20260301_100000", [{"role": "user", "content": "old, resumed today"}])
    store.save("20260302_100000", [{"role": "user", "content": "newer start"}])
    os.utime(episodes_dir / "20260301_100000_history.json", (2_000_000_000, 2_000_000_000))
    os.utime(episodes_dir / "20260302_100000_history.json", (1_900_000_000, 1_900_000_000))

    ids = [s["session_id"] for s in store.list_sessions()]

    assert ids == ["20260301_100000", "20260302_100000"]
