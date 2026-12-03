from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import AsyncMock

import pytest

from anton.core.memory.consolidator import (
    Consolidator,
    _ConsolidatedLesson,
    _ConsolidatedLessons,
)


@dataclass
class MockCell:
    """Minimal Cell stand-in for consolidator tests."""
    code: str = ""
    stdout: str = ""
    stderr: str = ""
    error: str | None = None
    description: str = ""
    estimated_time: str = ""
    logs: str = ""


@pytest.fixture()
def consolidator():
    return Consolidator()


class TestShouldReplay:
    def test_too_short(self, consolidator):
        cells = [MockCell()]
        assert consolidator.should_replay(cells) is False

    def test_long_session(self, consolidator):
        cells = [MockCell(description=f"Cell {i}") for i in range(5)]
        assert consolidator.should_replay(cells) is True

    def test_error_triggers(self, consolidator):
        cells = [MockCell(), MockCell(error="NameError: x is not defined")]
        assert consolidator.should_replay(cells) is True

    def test_cancelled_triggers(self, consolidator):
        cells = [MockCell(), MockCell(stderr="Process was cancelled")]
        assert consolidator.should_replay(cells) is True

    def test_clean_short_session(self, consolidator):
        cells = [MockCell(stdout="ok"), MockCell(stdout="done")]
        assert consolidator.should_replay(cells) is False


class TestReplayAndExtract:
    async def test_extracts_lessons(self, consolidator):
        cells = [
            MockCell(description="Fetch data", stdout="Got 100 rows"),
            MockCell(description="Parse JSON", error="JSONDecodeError: ..."),
            MockCell(description="Retry with fix", stdout="Success"),
        ]

        mock_llm = AsyncMock()
        mock_llm.generate_object_code = AsyncMock(
            return_value=_ConsolidatedLessons(
                items=[
                    _ConsolidatedLesson(
                        text="Always validate JSON before parsing",
                        kind="always",
                        scope="global",
                        confidence="high",
                    )
                ]
            )
        )

        engrams = await consolidator.replay_and_extract(cells, mock_llm)
        assert len(engrams) == 1
        assert engrams[0].text == "Always validate JSON before parsing"
        assert engrams[0].kind == "always"
        assert engrams[0].source == "consolidation"

    async def test_handles_empty_response(self, consolidator):
        cells = [MockCell(), MockCell()]
        mock_llm = AsyncMock()
        mock_llm.generate_object_code = AsyncMock(
            return_value=_ConsolidatedLessons(items=[])
        )

        engrams = await consolidator.replay_and_extract(cells, mock_llm)
        assert engrams == []

    async def test_handles_llm_failure(self, consolidator):
        cells = [MockCell(), MockCell()]
        mock_llm = AsyncMock()
        mock_llm.generate_object_code = AsyncMock(side_effect=Exception("API error"))

        engrams = await consolidator.replay_and_extract(cells, mock_llm)
        assert engrams == []

    async def test_skips_blank_text_entries(self, consolidator):
        """Defensive: even with forced schema, blank text should be skipped."""
        cells = [MockCell(), MockCell()]
        mock_llm = AsyncMock()
        mock_llm.generate_object_code = AsyncMock(
            return_value=_ConsolidatedLessons(
                items=[
                    _ConsolidatedLesson(text="valid", kind="lesson", scope="global"),
                    _ConsolidatedLesson(text="   ", kind="lesson", scope="project"),
                ]
            )
        )

        engrams = await consolidator.replay_and_extract(cells, mock_llm)
        assert len(engrams) == 1
        assert engrams[0].text == "valid"

    async def test_caps_at_five_lessons(self, consolidator):
        cells = [MockCell(), MockCell()]
        mock_llm = AsyncMock()
        mock_llm.generate_object_code = AsyncMock(
            return_value=_ConsolidatedLessons(
                items=[
                    _ConsolidatedLesson(text=f"lesson {i}")
                    for i in range(10)
                ]
            )
        )

        engrams = await consolidator.replay_and_extract(cells, mock_llm)
        assert len(engrams) == 5

    async def test_replay_and_extract_includes_existing_memory_when_provided(self, consolidator):
        mock_llm = AsyncMock()
        mock_llm.generate_object_code = AsyncMock(return_value=_ConsolidatedLessons(items=[]))
        cells = [MockCell(description="query data", stdout="ok"), MockCell(description="plot", error="KeyError")]

        await consolidator.replay_and_extract(
            cells, mock_llm, existing_memory="- Always inspect response keys before indexing"
        )
        msg_with = mock_llm.generate_object_code.call_args.kwargs["messages"][0]["content"]
        assert "Already recorded rules and lessons" in msg_with
        assert "Always inspect response keys before indexing" in msg_with

        await consolidator.replay_and_extract(cells, mock_llm)
        msg_without = mock_llm.generate_object_code.call_args.kwargs["messages"][0]["content"]
        assert "Already recorded rules and lessons" not in msg_without


class TestSessionConsolidationGating:
    @staticmethod
    def _make_session(tmp_path, *, cells=None, with_cortex: bool = True):
        from anton.core.memory.cortex import Cortex
        from anton.core.memory.hippocampus import Hippocampus
        from anton.core.session import ChatSession, ChatSessionConfig
        from anton.workspace import Workspace
        from tests.test_cloud_turn_session import _mock_llm

        ws = Workspace(tmp_path / "ws")
        ws.initialize()
        llm = _mock_llm()
        cortex = None
        if with_cortex:
            g, p = tmp_path / "mem_g", tmp_path / "mem_p"
            g.mkdir(exist_ok=True)
            p.mkdir(exist_ok=True)
            cortex = Cortex(global_hc=Hippocampus(g), project_hc=Hippocampus(p), mode="autopilot", llm_client=llm)
        return ChatSession(ChatSessionConfig(
            llm_client=llm, workspace=ws, cortex=cortex, cells=cells,
        ))

    async def test_does_not_reconsolidate_historical_cells_from_prior_turns(self, tmp_path):
        import asyncio
        from types import SimpleNamespace
        from anton.core.utils.scratchpad import observe_scratchpad_cell

        prior_cells = [MockCell(description=f"Prior {i}", error="Err" if i == 0 else None) for i in range(5)]
        session = self._make_session(tmp_path, cells=prior_cells)
        # Register a hydrated pad directly in _scratchpads._pads (as get_or_create does on
        # multi-turn sessions), so the unfixed `for pad in self._scratchpads.pads.values()`
        # loop would immediately fire consolidation on prior_cells.
        hydrated_pad = SimpleNamespace(cells=list(prior_cells))
        session._scratchpads._pads["main"] = hydrated_pad

        consolidate_calls = []

        async def fake_consolidate(cells):
            consolidate_calls.append(cells)

        session._consolidate = fake_consolidate

        # Turn ran zero new cells -> must NOT re-consolidate prior_cells
        session._maybe_consolidate_scratchpads()
        await asyncio.sleep(0)
        assert consolidate_calls == []

        # Turn ran 1 clean new cell -> pad now has 6 total cells (5 prior + 1 new),
        # but only 1 cell ran this turn -> must NOT re-consolidate.
        new_clean = MockCell(description="clean", stdout="ok")
        hydrated_pad.cells.append(new_clean)
        observe_scratchpad_cell(session, "main", new_clean)
        session._maybe_consolidate_scratchpads()
        await asyncio.sleep(0)
        assert consolidate_calls == []

    async def test_skips_duplicate_llm_call_when_active_cerebellum_covers_short_error_and_cancel_turns(self, tmp_path):
        import asyncio
        from anton.core.utils.scratchpad import observe_scratchpad_cell

        session = self._make_session(tmp_path, with_cortex=True)
        consolidate_calls = []

        async def fake_consolidate(cells):
            consolidate_calls.append(cells)

        session._consolidate = fake_consolidate

        # 1. Error cell covered by active Cerebellum (cortex + llm present)
        c1 = MockCell(description="step 1", error="KeyError: 'x'")
        c2 = MockCell(description="step 2", stdout="fixed")
        await session._cerebellum.on_post_execute(c1)
        await session._cerebellum.on_post_execute(c2)
        observe_scratchpad_cell(session, "main", c1)
        observe_scratchpad_cell(session, "main", c2)

        session._maybe_consolidate_scratchpads()
        await asyncio.sleep(0)
        assert consolidate_calls == []

        # 2. Cancelled/killed stderr cell covered by active Cerebellum
        session._cerebellum.reset()
        c3 = MockCell(description="step 3", stderr="Process was cancelled by user")
        c4 = MockCell(description="step 4", stdout="ok")
        await session._cerebellum.on_post_execute(c3)
        await session._cerebellum.on_post_execute(c4)
        observe_scratchpad_cell(session, "main", c3)
        observe_scratchpad_cell(session, "main", c4)

        session._maybe_consolidate_scratchpads()
        await asyncio.sleep(0)
        assert consolidate_calls == []

    async def test_fires_on_partial_coverage_inert_cerebellum_magicmock_and_long_turns(self, tmp_path):
        import asyncio
        from unittest.mock import MagicMock
        from anton.core.utils.scratchpad import observe_scratchpad_cell

        session = self._make_session(tmp_path, with_cortex=True)
        consolidate_calls = []

        async def fake_consolidate(cells):
            consolidate_calls.append(cells)

        session._consolidate = fake_consolidate

        # 1. Partial coverage: 2 errored cells, only 1 buffered -> Consolidator MUST still fire
        e1 = MockCell(description="err 1", error="KeyError")
        e2 = MockCell(description="err 2", stderr="Task killed (OOM)")
        await session._cerebellum.on_post_execute(e1)
        observe_scratchpad_cell(session, "main", e1)
        observe_scratchpad_cell(session, "main", e2)
        session._maybe_consolidate_scratchpads()
        await asyncio.sleep(0)
        assert len(consolidate_calls) == 1

        # 2. Long turn (>=5 new cells) -> Consolidator fires even when Cerebellum covers errors
        session._cerebellum.reset()
        cells_5 = [MockCell(description=f"step {i}", error="Err" if i == 0 else None) for i in range(5)]
        await session._cerebellum.on_post_execute(cells_5[0])
        for c in cells_5:
            observe_scratchpad_cell(session, "main", c)
        session._maybe_consolidate_scratchpads()
        await asyncio.sleep(0)
        assert len(consolidate_calls) == 2
        assert len(consolidate_calls[1]) == 5

        # Calling again without new cells does NOT re-fire
        session._maybe_consolidate_scratchpads()
        await asyncio.sleep(0)
        assert len(consolidate_calls) == 2

        # 3. MagicMock cerebellum must NOT suppress consolidation (`covered(c) is not True`)
        session._cerebellum = MagicMock()
        observe_scratchpad_cell(session, "main", MockCell(error="ValueError"))
        observe_scratchpad_cell(session, "main", MockCell(stdout="ok"))
        session._maybe_consolidate_scratchpads()
        await asyncio.sleep(0)
        assert len(consolidate_calls) == 3

        # 4. Inert cerebellum (cortex=None) cannot flush -> must NOT suppress consolidation
        inert = self._make_session(tmp_path / "inert", with_cortex=False)
        inert_calls = []

        async def fake_inert(cells):
            inert_calls.append(cells)

        inert._consolidate = fake_inert
        c_err = MockCell(error="RuntimeError")
        c_ok = MockCell(stdout="ok")
        await inert._cerebellum.on_post_execute(c_err)
        observe_scratchpad_cell(inert, "main", c_err)
        observe_scratchpad_cell(inert, "main", c_ok)
        assert inert._cerebellum.has_buffered(c_err) is False
        inert._maybe_consolidate_scratchpads()
        await asyncio.sleep(0)
        assert len(inert_calls) == 1

    async def test_cancelled_turn_skips_consolidation_and_clears_buffer(self, tmp_path):
        import asyncio
        from anton.core.utils.scratchpad import observe_scratchpad_cell

        session = self._make_session(tmp_path, with_cortex=True)
        consolidate_calls = []

        async def fake_consolidate(cells):
            consolidate_calls.append(cells)

        session._consolidate = fake_consolidate

        for i in range(5):
            observe_scratchpad_cell(session, "main", MockCell(description=f"step {i}", stdout="ok"))
        assert len(session._turn_executed_cells["main"]) == 5

        session._cancel_event.set()
        session._maybe_consolidate_scratchpads()
        await asyncio.sleep(0)
        assert consolidate_calls == []
        assert session._turn_executed_cells == {}

    async def test_session_consolidate_and_cerebellum_wire_existing_memory_and_scope(self, tmp_path):
        from unittest.mock import AsyncMock, MagicMock
        from anton.core.llm.identity import DeploymentIdentity
        from anton.core.memory.cortex import Cortex
        from anton.core.memory.hippocampus import Hippocampus
        from anton.core.session import ChatSession, ChatSessionConfig
        from anton.workspace import Workspace
        from tests.test_cloud_turn_session import _mock_llm

        ws = Workspace(tmp_path / "ws")
        ws.initialize()
        g, p = tmp_path / "mem_g", tmp_path / "mem_p"
        g.mkdir()
        p.mkdir()
        Hippocampus(p).encode_lesson("Check df columns before filtering.", topic="pandas")

        llm = _mock_llm()
        llm.generate_object_code = AsyncMock(return_value=_ConsolidatedLessons(items=[]))
        cortex = Cortex(global_hc=Hippocampus(g), project_hc=Hippocampus(p), mode="autopilot", llm_client=llm)

        session = ChatSession(ChatSessionConfig(
            llm_client=llm,
            workspace=ws,
            cortex=cortex,
            deployment_identity=DeploymentIdentity(kind="self-hosted", product_name="Cowork"),
            learned_memory_scope="personal",
        ))
        assert session._cerebellum._learned_memory_scope == "personal"

        cells = [MockCell(description="query data", stdout="ok"), MockCell(description="filter", error="KeyError")]
        await session._consolidate(cells)
        user_msg = llm.generate_object_code.call_args.kwargs["messages"][0]["content"]
        assert "Already recorded rules and lessons" in user_msg
        assert "Check df columns before filtering." in user_msg

        # learned_memory_scope='off' must NOT leak project lessons into consolidation or cerebellum
        llm.generate_object_code.reset_mock()
        session_off = ChatSession(ChatSessionConfig(
            llm_client=llm,
            workspace=ws,
            cortex=cortex,
            deployment_identity=DeploymentIdentity(kind="self-hosted", product_name="Cowork"),
            learned_memory_scope="off",
        ))
        assert session_off._cerebellum._learned_memory_scope == "off"
        await session_off._consolidate(cells)
        user_msg_off = llm.generate_object_code.call_args.kwargs["messages"][0]["content"]
        assert "Check df columns before filtering." not in user_msg_off
