"""An artifact another chat, or the user, changes while this chat's cell runs is not this chat's edit."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from anton.core.artifacts import ArtifactStore
from anton.core.artifacts.turn_overlap import begin_turn, end_turn
from anton.core.tools import tool_handlers
from anton.core.tools.tool_handlers import (
    changed_by_others,
    check_cell_artifacts,
    handle_create_artifact,
    snapshot_existing_artifacts,
    track_edits_since,
)


class Chat:
    """The ChatSession attributes the artifact handlers read, with one scratchpad."""

    def __init__(self, root, name):
        self._workspace = SimpleNamespace(artifacts_dir=root)
        self._session_id = name
        self._turn_count = 0
        self._artifacts_touched: set[str] = set()
        self._data_vault = None
        self._staging_leftover_stamps: dict = {}
        self.cells: list = []
        self._scratchpads = SimpleNamespace(pads={"main": SimpleNamespace(cells=self.cells)})
        self._artifact_turn = None

    def ran(self, code):
        self.cells.append(SimpleNamespace(code=code))


@pytest.fixture()
def root(tmp_path):
    return tmp_path / "artifacts"


@pytest.fixture()
def chats(root):
    """Two chats of one project whose turns overlap."""
    one, two = Chat(root, "chat-1"), Chat(root, "chat-2")
    for chat in (one, two):
        chat._artifact_turn = begin_turn(root, chat._session_id)
    yield one, two
    for chat in (one, two):
        end_turn(chat._artifact_turn)


async def _artifact(chat, name) -> str:
    """An artifact `chat` made in an earlier turn."""
    root = chat._workspace.artifacts_dir
    await handle_create_artifact(chat, {"name": name, "description": "d", "type": "html-app"})
    slug = next(a.slug for a in ArtifactStore(root).list() if a.name == name)
    (root / slug / "index.html").write_text("<p>v1</p>")
    chat._artifacts_touched.clear()
    return slug


def _cell(chat, *changes, code="work()"):
    """A cell of `chat`, with files that change on disk while it runs, whoever writes them."""
    root = chat._workspace.artifacts_dir
    store = ArtifactStore(root)
    before = snapshot_existing_artifacts(store)
    for slug, rel in changes:
        (root / slug / rel).write_text("<p>changed while it ran</p>")
    chat.ran(code)
    track_edits_since(chat, store, before, after=snapshot_existing_artifacts(store))


def _chats_in_provenance(root, slug):
    return [entry["conversation"] for entry in json.loads((root / slug / "metadata.json").read_text())["provenance"]]


async def test_another_chats_write_during_a_cell_is_not_this_chats(chats, root):
    one, two = chats
    chart, widget = await _artifact(one, "Chart"), await _artifact(two, "Widget")
    _cell(two, (chart, "index.html"), (widget, "index.html"))
    assert two._artifacts_touched == {widget}
    assert _chats_in_provenance(root, chart) == ["chat-1"]


async def test_an_artifact_the_code_names_is_this_chats_edit(chats):
    one, two = chats
    chart = await _artifact(one, "Chart")
    two.ran(f"page = root / '{chart}' / 'index.html'")
    _cell(two, (chart, "index.html"), code="page.write_text(html)")
    assert two._artifacts_touched == {chart}


async def test_an_artifact_named_before_the_scratchpad_was_compacted_is_still_known(chats):
    one, two = chats
    chart = await _artifact(one, "Chart")
    two._scratchpads.pads["main"].compacted_cells = (SimpleNamespace(code=f"page = root / '{chart}'"),)
    _cell(two, (chart, "index.html"))
    assert two._artifacts_touched == {chart}


async def test_an_artifact_a_tool_of_this_turn_touched_is_never_someone_elses(chats, root):
    one, two = chats
    chart = await _artifact(one, "Chart")
    two._artifacts_touched.add(chart)
    store = ArtifactStore(root)
    before = snapshot_existing_artifacts(store)
    (root / chart / "index.html").write_text("<p>changed while it ran</p>")
    assert changed_by_others(two, store, before, after=snapshot_existing_artifacts(store)) == frozenset()


async def test_an_artifact_this_chat_worked_on_is_its_edit(chats):
    one, _ = chats
    chart = await _artifact(one, "Chart")
    _cell(one, (chart, "index.html"))
    assert one._artifacts_touched == {chart}


async def test_an_edit_is_credited_without_being_named_when_no_other_turn_ran(root):
    one, two = Chat(root, "chat-1"), Chat(root, "chat-2")
    chart = await _artifact(one, "Chart")
    two._artifact_turn = begin_turn(root, "chat-2")
    try:
        _cell(two, (chart, "index.html"))
    finally:
        end_turn(two._artifact_turn)
    assert two._artifacts_touched == {chart}


@pytest.mark.parametrize("state", ["state.json", "snapshot.json"])
async def test_what_the_user_does_in_a_page_is_not_a_chats_edit(root, state):
    chat = Chat(root, "chat-1")
    widget = await _artifact(chat, "Widget")
    _cell(chat, (widget, state))
    assert chat._artifacts_touched == set()


async def test_naming_only_the_artifact_does_not_make_its_saved_state_an_edit(root):
    chat = Chat(root, "chat-1")
    widget = await _artifact(chat, "Widget")
    _cell(chat, (widget, "state.json"), code=f"print((root / '{widget}' / 'index.html').read_text())")
    assert chat._artifacts_touched == set()


async def test_a_cell_that_names_the_state_file_edits_it(root):
    chat = Chat(root, "chat-1")
    widget = await _artifact(chat, "Widget")
    _cell(chat, (widget, "state.json"), code=f"(root / '{widget}' / 'state.json').write_text(state)")
    assert chat._artifacts_touched == {widget}


async def test_a_page_edited_along_with_its_state_is_an_edit(root):
    chat = Chat(root, "chat-1")
    widget = await _artifact(chat, "Widget")
    _cell(chat, (widget, "state.json"), (widget, "index.html"))
    assert chat._artifacts_touched == {widget}


async def test_another_chats_page_is_not_checked_after_this_chats_cell(chats, root, monkeypatch):
    one, two = chats
    chart, widget = await _artifact(one, "Chart"), await _artifact(two, "Widget")
    checked = []
    monkeypatch.setattr(
        tool_handlers, "_check_pages",
        lambda store, pages, **_: checked.extend(page.slug for page in pages) or tool_handlers.ArtifactLint(),
    )
    store = ArtifactStore(root)
    before = snapshot_existing_artifacts(store)
    for slug in (chart, widget):
        (root / slug / "index.html").write_text("<p>changed while it ran</p>")
    await check_cell_artifacts(two, store=store, before=before)
    assert checked == [widget]
