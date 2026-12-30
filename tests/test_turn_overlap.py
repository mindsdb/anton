"""Running turns on one artifacts folder know which other chats overlap them."""

from __future__ import annotations

from anton.core.artifacts import turn_overlap
from anton.workspace import Workspace


async def _turn(session, monkeypatch):
    """`session`'s running turn, stopped at its first event."""
    async def inner(*_args, **_kwargs):
        yield "event"

    monkeypatch.setattr(session, "_turn_stream_inner", inner)
    turn = session.turn_stream("hi")
    await anext(turn)
    return turn


async def test_running_turns_of_one_project_know_each_other(make_session, tmp_path, monkeypatch):
    def session(name, folder="shared"):
        return make_session(workspace=Workspace(tmp_path / folder), session_id=name)

    one, two, elsewhere = session("chat-1"), session("chat-2"), session("chat-3", "other")
    turns = [await _turn(chat, monkeypatch) for chat in (one, elsewhere)]
    assert one._artifact_turn.others == set()
    turns.append(await _turn(two, monkeypatch))
    assert one._artifact_turn.others == {"chat-2"} and two._artifact_turn.others == {"chat-1"}
    assert elsewhere._artifact_turn.others == set()
    # A turn that ended still overlapped the one that goes on.
    await turns[0].aclose()
    assert two._artifact_turn.others == {"chat-1"}
    for turn in turns[1:]:
        await turn.aclose()
    assert turn_overlap._running == {}


async def test_a_turn_overlaps_until_its_cleanup_is_done(make_session, tmp_path, monkeypatch):
    session = make_session(workspace=Workspace(tmp_path), session_id="chat-1")
    running = []

    async def inner(*_args, **_kwargs):
        try:
            yield "event"
        finally:
            running.extend(turn.conversation for turns in turn_overlap._running.values() for turn in turns)

    monkeypatch.setattr(session, "_turn_stream_inner", inner)
    turn = session.turn_stream("hi")
    await anext(turn)
    await turn.aclose()
    assert running == ["chat-1"] and turn_overlap._running == {}


async def test_two_turns_of_one_chat_are_not_each_others_and_both_end(make_session, tmp_path, monkeypatch):
    session = make_session(workspace=Workspace(tmp_path), session_id="chat-1")
    turns = [await _turn(session, monkeypatch) for _ in range(2)]
    assert session._artifact_turn.others == set()
    for turn in turns:
        await turn.aclose()
    assert turn_overlap._running == {}


async def test_a_session_without_a_conversation_registers_no_turn(make_session, tmp_path, monkeypatch):
    session = make_session(workspace=Workspace(tmp_path))
    turn = await _turn(session, monkeypatch)
    assert session._artifact_turn is None
    await turn.aclose()
