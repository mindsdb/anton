"""Focused unit tests for CoworkPage filters/rowDetails, ArtifactEditor guards, and content-hash consolidation dedup."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import anton.core.session as sess_mod
from anton.core.artifact_editor.prompts import COWORK_PAGE_API
from anton.core.memory.consolidator import _ConsolidatedLessons
from anton.core.session import ChatSession
from anton.core.tools.generate_artifact.component_page import (
    _COWORK_SECTION_ALLOWED_KEYS,
    document,
)


@dataclass
class _Cell:
    code: str = ""
    stdout: str = ""
    stderr: str = ""
    error: str | None = None
    description: str = ""


class _MemPads:
    def __init__(self, store: dict[str, str], cells: list[_Cell]):
        self._store = store
        self.pads = {"default": SimpleNamespace(cells=cells)}

    def read_conversation_text(self, name: str) -> str | None:
        return self._store.get(name)

    def write_conversation_text(self, name: str, content: str) -> None:
        self._store[name] = content


def test_cowork_page_accepts_table_filters_and_row_details():
    src = """
CoworkPage({
  title: 'Status',
  sections: [
    {
      type: 'table',
      title: 'Items',
      columns: [{key: 'id', label: 'ID'}, {key: 'group', label: 'Group'}],
      rows: [{id: 'A1', group: 'North', detail: 'Extra'}],
      filters: [{key: 'group', label: 'Group'}],
      rowDetails: {fields: [{key: 'detail', label: 'Detail'}]},
    }
  ]
});
"""
    html = document(src)
    assert "CoworkPage" in html
    assert "getField" in html
    assert "filters" in _COWORK_SECTION_ALLOWED_KEYS["table"]
    assert "rowDetails" in _COWORK_SECTION_ALLOWED_KEYS["table"]
    assert "filters" in COWORK_PAGE_API
    assert "rowDetails" in COWORK_PAGE_API


def test_cowork_page_rejects_unknown_section_key():
    bad = """
CoworkPage({
  title: 'Status',
  sections: [
    {
      type: 'table',
      title: 'Items',
      columns: [{key: 'id', label: 'ID'}],
      rows: [{id: 'A1'}],
      filter: {key: 'id'},
    }
  ]
});
"""
    with pytest.raises(ValueError):
        document(bad)


def test_cowork_page_rejects_injected_style_element():
    bad_style = (
        "const st = document.createElement('style'); st.textContent = 'body{}'; "
        "document.head.appendChild(st); CoworkPage({title: 'T', sections: []});\n"
    )
    with pytest.raises(ValueError, match="style"):
        document(bad_style)


async def test_persisted_content_hash_dedup_skips_reloaded_cells_but_not_fresh_cells():
    store: dict[str, str] = {}
    cells_turn1 = [_Cell(code=f"x={i}", stdout=str(i)) for i in range(5)]

    s1 = ChatSession.__new__(ChatSession)
    s1._llm = AsyncMock()
    s1._llm.generate_object_code = AsyncMock(return_value=_ConsolidatedLessons(items=[]))
    s1._cortex = None
    s1._scratchpads = _MemPads(store, cells_turn1)

    scheduled: list[asyncio.Task] = []
    orig_create_task = asyncio.create_task

    def _capture(coro, **kwargs):
        t = orig_create_task(coro, **kwargs)
        scheduled.append(t)
        return t

    old_ct = sess_mod.asyncio.create_task
    sess_mod.asyncio.create_task = _capture
    try:
        s1._maybe_consolidate_scratchpads()
        assert len(scheduled) == 1
        await scheduled[0]

        # Fresh ChatSession reloading the exact same 5 cells -> skipped (0 duplicate calls).
        s2 = ChatSession.__new__(ChatSession)
        s2._llm = s1._llm
        s2._cortex = None
        s2._scratchpads = _MemPads(store, list(cells_turn1))
        s2._maybe_consolidate_scratchpads()
        assert len(scheduled) == 1

        # Fresh ChatSession with distinct new cells -> NOT skipped.
        fresh_cells = [_Cell(code="y=1", stdout="1"), _Cell(code="z=1/0", error="ZeroDivisionError")]
        s3 = ChatSession.__new__(ChatSession)
        s3._llm = s1._llm
        s3._cortex = None
        s3._scratchpads = _MemPads(store, fresh_cells)
        s3._maybe_consolidate_scratchpads()
        assert len(scheduled) == 2
        await scheduled[1]
    finally:
        sess_mod.asyncio.create_task = old_ct


@pytest.mark.parametrize("extra", ["height: 300", "note: 'n'", "subtitle: 's'", "sort: {key: 'id'}"])
def test_cowork_page_ignores_an_unknown_key_that_is_not_a_misspelling(extra):
    src = (
        "CoworkPage({title: 'T', sections: [{type: 'table', title: 'Items', "
        f"columns: [{{key: 'id', label: 'ID'}}], rows: [{{id: 'A1'}}], {extra}}}]}});"
    )
    assert "CoworkPage" in document(src)


@pytest.mark.parametrize(("section", "typo", "meant"), [
    ("{type: 'table', title: 'X', columns: [], rows: [], rowDetail: true}", "rowDetail", "rowDetails"),
    ("{type: 'chart', title: 'C', options: {series: []}}", "options", "option"),
    ("{type: 'table', title: 'X', columns: [], rwos: []}", "rwos", "rows"),
    ("{type: 'table', title: 'X', columns: [], Rows: []}", "Rows", "rows"),
    ("{type: 'table', title: 'X', columns: [], ROWS: []}", "ROWS", "rows"),
])
def test_cowork_page_rejects_a_misspelled_key_and_names_the_right_one(section, typo, meant):
    with pytest.raises(ValueError, match=rf"'{typo}'.*did you mean '{meant}'"):
        document(f"CoworkPage({{title: 'T', sections: [{section}]}});")


def test_cowork_page_reports_every_misspelled_key_in_one_error():
    src = "CoworkPage({title: 'T', sections: [{type: 'table', title: 'X', columns: [], rwos: [], rowDetail: true}]});"
    with pytest.raises(ValueError) as exc:
        document(src)
    msg = str(exc.value)
    assert "'rwos' (did you mean 'rows'?)" in msg
    assert "'rowDetail' (did you mean 'rowDetails'?)" in msg
