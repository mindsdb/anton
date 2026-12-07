from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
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
        assert consolidator.last_replay_failed is True

    async def test_empty_result_is_not_a_failure(self, consolidator):
        mock_llm = AsyncMock()
        mock_llm.generate_object_code = AsyncMock(
            return_value=_ConsolidatedLessons(items=[])
        )

        await consolidator.replay_and_extract([MockCell(), MockCell()], mock_llm)
        assert consolidator.last_replay_failed is False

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


class TestConsolidationWatermarkRewind:
    """A failed or cancelled consolidation must not consume its cells."""

    @staticmethod
    def _session(llm):
        from anton.core.session import ChatSession

        session = ChatSession.__new__(ChatSession)
        session._llm = llm
        session._cortex = None
        session._scratchpads = SimpleNamespace()
        session._consolidated_cell_counts = {"pad": 3}
        return session

    async def test_failed_call_rewinds_the_watermark(self):
        llm = AsyncMock()
        llm.generate_object_code = AsyncMock(side_effect=Exception("API error"))
        session = self._session(llm)

        await session._consolidate(
            [MockCell(), MockCell(), MockCell()], pad_name="pad", advanced_to=3, previous=1
        )
        assert session._consolidated_cell_counts == {"pad": 1}

    async def test_cancelled_call_rewinds_the_watermark(self):
        import asyncio

        llm = AsyncMock()
        llm.generate_object_code = AsyncMock(side_effect=asyncio.CancelledError())
        session = self._session(llm)

        with pytest.raises(asyncio.CancelledError):
            await session._consolidate(
                [MockCell(), MockCell(), MockCell()], pad_name="pad", advanced_to=3, previous=1
            )
        assert session._consolidated_cell_counts == {"pad": 1}

    async def test_success_keeps_the_watermark(self):
        llm = AsyncMock()
        llm.generate_object_code = AsyncMock(return_value=_ConsolidatedLessons(items=[]))
        session = self._session(llm)

        await session._consolidate(
            [MockCell(), MockCell(), MockCell()], pad_name="pad", advanced_to=3, previous=1
        )
        assert session._consolidated_cell_counts == {"pad": 3}

    async def test_a_moved_watermark_is_left_alone(self):
        llm = AsyncMock()
        llm.generate_object_code = AsyncMock(side_effect=Exception("API error"))
        session = self._session(llm)
        session._consolidated_cell_counts = {"pad": 0}  # pad was reset meanwhile

        await session._consolidate(
            [MockCell(), MockCell(), MockCell()], pad_name="pad", advanced_to=3, previous=1
        )
        assert session._consolidated_cell_counts == {"pad": 0}
