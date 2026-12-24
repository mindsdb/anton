"""Tests for the persisted-summary compaction result (ENG-664).

Covers `ChatSession.last_compaction` (what a host reads to persist the
summary + cutoff) and the "skip if there's little new material" guard in
`_summarize_history`. The once-per-turn guard (`_compacted_this_turn`) is
already covered by `TestContextCompaction` in test_chat.py.
"""

from __future__ import annotations

import logging
from unittest.mock import AsyncMock, MagicMock

import pytest

from anton.core import session as session_mod
from anton.core.session import (
    ChatSession,
    ChatSessionConfig,
    _COMPACTED_MARKER,
    _summarizer_input_budget,
)
from anton.core.llm.provider import LLMResponse, Usage
from tests.conftest import make_mock_llm


def _msg(role: str, text: str) -> dict:
    return {"role": role, "content": text}


def _summarize_response(text: str) -> LLMResponse:
    return LLMResponse(content=text, usage=Usage(input_tokens=10, output_tokens=20))


def _alternating_history(n: int, body: str) -> list[dict]:
    return [_msg("user" if i % 2 == 0 else "assistant", body) for i in range(n)]


class TestLastCompaction:
    async def test_none_before_any_compaction(self):
        session = ChatSession(ChatSessionConfig(
            llm_client=make_mock_llm(), initial_history=_alternating_history(10, "hi"),
        ))
        assert session.last_compaction is None

    async def test_populated_after_compaction(self):
        original = _alternating_history(10, "x" * 50)
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(return_value=_summarize_response("## Goal\nTest goal"))

        session = ChatSession(ChatSessionConfig(llm_client=mock_llm, initial_history=original))
        assert await session._summarize_history() is True  # actually compacted

        # split = min(int(10*0.6), 10-4) = 6 — matches the plain 60/40 cut since
        # none of these messages carry tool_result blocks.
        compaction = session.last_compaction
        assert compaction is not None
        assert compaction["covered_through"] == 6
        assert compaction["summary"].startswith(_COMPACTED_MARKER)
        assert "## Goal\nTest goal" in compaction["summary"]
        # history[0] is exactly the summary reported by last_compaction.
        assert session.history[0]["content"] == compaction["summary"]
        # The last 4 (uncompacted) turns survive verbatim, in order.
        assert session.history[-4:] == original[6:]

    async def test_a_compaction_moves_the_history_generation_and_a_declined_one_does_not(self):
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(return_value=_summarize_response("## Goal\nTest goal"))
        session = ChatSession(ChatSessionConfig(llm_client=mock_llm, initial_history=_alternating_history(10, "x" * 50)))
        assert session.history_generation == 0
        assert await session._summarize_history() is True
        assert session.history_generation == 1

        mock_llm.summarize = AsyncMock(return_value=_summarize_response("Let me re-read the files first."))
        declined = ChatSession(ChatSessionConfig(llm_client=mock_llm, initial_history=_alternating_history(10, "x" * 50)))
        assert await declined._summarize_history() is False
        assert declined.history_generation == 0

    async def test_a_reply_that_is_not_a_record_keeps_history(self):
        original = _alternating_history(10, "x" * 50)
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(return_value=_summarize_response(
            "I have most of the picture. Let me re-read the files in smaller chunks."
        ))
        session = ChatSession(ChatSessionConfig(llm_client=mock_llm, initial_history=original))

        assert await session._summarize_history() is False

        assert session.history == original
        assert session.last_compaction is None

    @pytest.mark.parametrize("record", [
        "### Goal\nship it", "**Goal**\nship it", "## 1. Goal\nship it", "Here is the record.\n## Remaining\n- x",
        "Goal: ship it\nRemaining: test it",
    ])
    async def test_a_record_with_other_heading_styles_is_kept(self, record):
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(return_value=_summarize_response(record))
        session = ChatSession(ChatSessionConfig(
            llm_client=mock_llm, initial_history=_alternating_history(10, "x" * 50),
        ))

        assert await session._summarize_history() is True

    @pytest.mark.parametrize("pairs", range(3, 12))
    async def test_a_tool_loop_compacts_at_every_length_without_splitting_a_pair(self, pairs):
        history = [_msg("user", "do the task")]
        for i in range(pairs):
            history.append({"role": "assistant", "content": [
                {"type": "tool_use", "id": f"t{i}", "name": "scratchpad", "input": {"code": "x" * 50}},
            ]})
            history.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": f"t{i}", "content": "y" * 50},
            ]})
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(return_value=_summarize_response("## Goal\ndo the task"))
        session = ChatSession(ChatSessionConfig(llm_client=mock_llm, initial_history=history))

        assert await session._summarize_history() is True

        recent = history[session.last_compaction["covered_through"]:]
        assert recent[0]["role"] == "assistant"
        assert session.history[1:] == recent

    async def test_large_recent_messages_are_folded_down_to_the_recent_budget(self):
        """12 small messages then 8 large ones: a cut by message count folds too little to act."""
        small = _alternating_history(12, "s" * 2_000)
        large = [_msg("user" if i % 2 == 0 else "assistant", f"{i}" + "L" * 20_000) for i in range(8)]
        history = small + large
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(return_value=_summarize_response("## Goal\nship it"))
        session = ChatSession(ChatSessionConfig(llm_client=mock_llm, initial_history=history))

        assert await session._summarize_history() is True

        kept = history[session.last_compaction["covered_through"]:]
        assert len(kept) >= 4
        assert sum(len(m["content"]) for m in kept) <= session_mod._COMPACTION_RECENT_TOKENS * 4

    @pytest.mark.parametrize("prior", [None, f"{_COMPACTED_MARKER}\n## Goal\nolder record"])
    async def test_the_turns_are_framed_as_a_record_with_the_instruction_last(self, prior):
        """A transcript ending in the agent's own words, with the instruction only
        in the system prompt, gets continued by some models instead of summarized."""
        history = _alternating_history(10, "x" * 50)
        if prior:
            history[0] = _msg("user", prior)
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(return_value=_summarize_response("## Goal\nship it"))
        session = ChatSession(ChatSessionConfig(llm_client=mock_llm, initial_history=history))

        assert await session._summarize_history() is True

        sent = mock_llm.summarize.call_args.kwargs["messages"][0]["content"]
        start, end = sent.index("<conversation>"), sent.rindex("</conversation>")
        assert start < sent.index("x" * 50) < end
        assert sent[end + len("</conversation>"):].strip()

    async def test_budget_ignores_the_larger_stream_budget(self):
        """Compaction is a non-streamed call: it stays under the client's own
        max_tokens even when streamed calls get more room."""
        mock_llm = make_mock_llm()
        mock_llm.max_tokens = 4096
        mock_llm.stream_budget = MagicMock(return_value=16384)
        mock_llm.summarize = AsyncMock(return_value=_summarize_response("## Goal\nx"))

        session = ChatSession(ChatSessionConfig(
            llm_client=mock_llm, initial_history=_alternating_history(10, "x" * 50),
        ))
        assert await session._summarize_history() is True

        assert mock_llm.summarize.await_args.kwargs["max_tokens"] == 4096

    async def test_failed_summarize_reports_no_compaction(self):
        """A transient summarize error must NOT be reported as a compaction —
        the host would otherwise persist the fact-free placeholder as the
        durable summary, and it can never self-heal (it carries the marker)."""
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(side_effect=RuntimeError("blip"))

        original = _alternating_history(10, "x" * 50)
        session = ChatSession(ChatSessionConfig(
            llm_client=mock_llm, initial_history=list(original),
        ))
        # Returns False so callers skip `_compacted_this_turn` and the
        # StreamContextCompacted event for a compaction that didn't happen.
        assert await session._summarize_history() is False

        assert session.last_compaction is None
        # A failed summarization must NOT mutate history — the earlier turns
        # stay intact rather than being replaced by a fact-free placeholder
        # (ENG-1274).
        assert session.history == original

    async def test_hard_truncate_clears_compaction_record(self):
        """compact then hard_truncate in one turn (the recovery ladder's
        double-overflow path): history[0] is now the truncation placeholder,
        so last_compaction must report None, not the placeholder."""
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(return_value=_summarize_response("## Goal\nx"))

        session = ChatSession(ChatSessionConfig(
            llm_client=mock_llm, initial_history=_alternating_history(10, "x" * 50),
        ))
        await session._summarize_history()
        assert session.last_compaction is not None  # precondition
        session.hard_truncate_history()

        assert session.last_compaction is None


class TestSummarizerInputBudget:
    """ENG-1291: the summariser's input budget and which end survives it."""

    async def test_newest_folded_turn_reaches_the_summarizer(self):
        """A conversation this size fits the summariser's window whole, so no
        folded turn may be dropped — the old 8,000-char head-cut kept turn 0 and
        discarded turn 23, which is where current state lives."""
        history = [
            _msg("user" if i % 2 == 0 else "assistant", f"turn-{i} " + "x" * 1200)
            for i in range(40)
        ]
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(return_value=_summarize_response("## Goal\nx"))

        session = ChatSession(ChatSessionConfig(llm_client=mock_llm, initial_history=history))
        assert await session._summarize_history() is True

        sent = mock_llm.summarize.await_args.kwargs["messages"][0]["content"]
        # compacted_count = min(int(40*0.6), 40-4) = 24 → turns 0..23 are folded.
        assert "turn-0 " in sent
        assert "turn-23 " in sent

    async def test_clip_keeps_the_tail_when_the_budget_binds(self, caplog, monkeypatch):
        """The regime the fix is about: material larger than the budget. The old
        head-cut kept turn 0 and dropped everything after it — the tail-biased
        clip has to do the opposite, and say so in the log."""
        history = [
            _msg("user" if i % 2 == 0 else "assistant", f"turn-{i} " + "x" * 1200)
            for i in range(40)
        ]
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(return_value=_summarize_response("## Goal\nx"))
        monkeypatch.setattr(session_mod, "_summarizer_input_budget", lambda *a, **kw: 6000)

        session = ChatSession(ChatSessionConfig(llm_client=mock_llm, initial_history=history))
        with caplog.at_level(logging.WARNING, logger="anton.core.session"):
            assert await session._summarize_history() is True

        sent = mock_llm.summarize.await_args.kwargs["messages"][0]["content"]
        assert "turn-23 " in sent  # newest folded turn — what the head-cut lost
        assert "turn-12 " not in sent  # the middle is what gets elided
        assert "chars elided" in sent  # the drop is marked, not silent
        assert "input clipped" in caplog.text

    def test_budget_scales_with_the_window(self):
        # 200k-token window vs the 128k default for an unknown id.
        assert _summarizer_input_budget("claude-sonnet-4-6") > _summarizer_input_budget("mystery-1")

    def test_carried_forward_summary_shares_the_budget(self):
        full = _summarizer_input_budget("claude-sonnet-4-6")
        assert _summarizer_input_budget("claude-sonnet-4-6", reserved=5000) == full - 5000


class TestTruncatedRecord:
    async def test_partial_record_is_kept_and_logged_not_retried(self, caplog):
        """ENG-1291: hitting a cap 4x the requested length means the model ignored
        the length instruction, so more room only buys more of the same. Keep the
        partial record — it still beats the reactive path, which discards history —
        but leave a log line so it's identifiable."""
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(return_value=LLMResponse(
            content="## Goal\nhalf-writ",
            usage=Usage(input_tokens=10, output_tokens=8192),
            stop_reason="max_tokens",
        ))

        session = ChatSession(ChatSessionConfig(
            llm_client=mock_llm, initial_history=_alternating_history(10, "x" * 50),
        ))
        with caplog.at_level(logging.WARNING, logger="anton.core.session"):
            assert await session._summarize_history() is True

        mock_llm.summarize.assert_awaited_once()
        assert mock_llm.summarize.await_args.kwargs["max_tokens"] == 8192
        assert "half-writ" in session.history[0]["content"]
        assert "truncated" in caplog.text

    async def test_last_resort_folds_behind_a_marker_instead_of_declining(self, caplog):
        """The reactive callers run after the provider already rejected the
        request. Declining there sends the retry into `hard_truncate_history`
        (4 messages kept) — folding behind a marker keeps the newest ~40%."""
        original = _alternating_history(10, "x" * 50)
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(return_value=LLMResponse(
            content="   \n  ",  # whitespace-only counts as empty
            usage=Usage(input_tokens=10, output_tokens=8192),
            stop_reason="max_tokens",
        ))

        session = ChatSession(ChatSessionConfig(
            llm_client=mock_llm, initial_history=list(original),
        ))
        with caplog.at_level(logging.WARNING, logger="anton.core.session"):
            assert await session._summarize_history(last_resort=True) is True

        assert session.history[-4:] == original[6:]  # newest turns survive
        assert "No summary of them is available" in session.history[0]["content"]
        # The host must not replay a marker as the conversation's summary.
        assert session.last_compaction is None

    async def test_marker_does_not_overwrite_an_earlier_compactions_summary(self):
        """Compact successfully, then hit the last-resort marker later in the
        same session. The marker replaces history[0], so reporting the summary
        by reading that slot would hand the host the marker text under the
        earlier compaction's count — and the messages it covers would be
        replaced by "no summary is available" in every later turn."""
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(return_value=_summarize_response("## Goal\nreal"))

        session = ChatSession(ChatSessionConfig(
            llm_client=mock_llm, initial_history=_alternating_history(10, "x" * 50),
        ))
        assert await session._summarize_history() is True
        first = session.last_compaction

        session._history.extend(_alternating_history(10, "y" * 50))
        mock_llm.summarize = AsyncMock(return_value=_summarize_response("   "))
        assert await session._summarize_history(last_resort=True) is True

        assert "No summary of them is available" in session.history[0]["content"]
        assert session.last_compaction == first

    async def test_nothing_is_recorded_after_a_marker_folded_turns_away(self):
        """The marker drops turns instead of summarizing them. A later
        compaction summarizes what's left — including the marker line, not the
        turns behind it — so recording it would tell the host those turns are
        covered and stop them ever being replayed."""
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(return_value=_summarize_response("  "))

        session = ChatSession(ChatSessionConfig(
            llm_client=mock_llm, initial_history=_alternating_history(20, "x" * 50),
        ))
        assert await session._summarize_history(last_resort=True) is True
        assert session.last_compaction is None

        session._history.extend(_alternating_history(10, "y" * 50))
        mock_llm.summarize = AsyncMock(return_value=_summarize_response("## Goal\nreal"))
        assert await session._summarize_history() is True

        assert session.last_compaction is None


class TestSecondCompactionInOneTurn:
    """The reactive overflow path compacts without the once-per-turn guard, so
    a turn that compacts proactively and then overflows compacts twice."""

    async def test_covered_through_stays_in_seed_coordinates(self):
        """The second compaction indexes a history the first one already
        rewrote as [summary, separator, rest]. Reporting that raw index would
        undercount what's folded, and the host would keep replaying turns the
        summary already covers — the heavy conversations this is for would
        never stop being re-summarized."""
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(return_value=_summarize_response("## Goal\nfirst"))

        session = ChatSession(ChatSessionConfig(
            llm_client=mock_llm, initial_history=_alternating_history(20, "x" * 50),
        ))
        assert await session._summarize_history() is True
        assert session.last_compaction["covered_through"] == 12
        # [summary, separator, seed12..seed19]
        assert len(session.history) == 10

        session._history.extend(_alternating_history(4, "y" * 50))
        mock_llm.summarize = AsyncMock(return_value=_summarize_response("## Goal\nsecond"))
        assert await session._summarize_history() is True

        # Folds history[:8] = summary + separator + seed12..seed17, i.e. the
        # seed through index 17. The raw count would have said 8.
        assert session.last_compaction["covered_through"] == 18
        assert "second" in session.last_compaction["summary"]

    async def test_covered_through_never_runs_past_the_seed(self):
        """A second compaction can fold this turn's own messages too; those are
        the host's current input, not history it can put behind a cutoff."""
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(return_value=_summarize_response("## Goal\nfirst"))

        session = ChatSession(ChatSessionConfig(
            llm_client=mock_llm, initial_history=_alternating_history(20, "x" * 50),
        ))
        assert await session._summarize_history() is True

        session._history.extend(_alternating_history(10, "y" * 50))
        mock_llm.summarize = AsyncMock(return_value=_summarize_response("## Goal\nsecond"))
        assert await session._summarize_history() is True

        assert session.last_compaction["covered_through"] == 20  # the whole seed

    async def test_empty_record_leaves_history_intact(self, caplog):
        """A generation cut off before any text is a "success" carrying no
        record — `raise_on_empty_response` returns early on any stop_reason.
        Substituting a placeholder would replace real turns with a fact-free
        line that can never self-heal (ENG-1274)."""
        original = _alternating_history(10, "x" * 50)
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(return_value=LLMResponse(
            content="",
            usage=Usage(input_tokens=10, output_tokens=8192),
            stop_reason="max_tokens",
        ))

        session = ChatSession(ChatSessionConfig(
            llm_client=mock_llm, initial_history=list(original),
        ))
        with caplog.at_level(logging.WARNING, logger="anton.core.session"):
            assert await session._summarize_history() is False

        assert session.history == original
        assert session.last_compaction is None
        assert "no state record" in caplog.text

    async def test_budget_never_exceeds_the_client_ceiling(self):
        """A host configuring a smaller `max_tokens` would otherwise get a 400 on
        every compaction, logged only as an exception type name."""
        mock_llm = make_mock_llm()
        mock_llm.max_tokens = 4096
        mock_llm.summarize = AsyncMock(return_value=_summarize_response("## Goal\nx"))

        session = ChatSession(ChatSessionConfig(
            llm_client=mock_llm, initial_history=_alternating_history(10, "x" * 50),
        ))
        assert await session._summarize_history() is True

        assert mock_llm.summarize.await_args.kwargs["max_tokens"] == 4096


class TestSkipWhenLittleNewMaterial:
    async def test_skips_llm_call_when_old_turns_are_negligible(self):
        """Old turns tiny, recent turns huge — folding them in wouldn't
        meaningfully shrink history, so don't pay for the LLM round-trip."""
        history = _alternating_history(6, "ok") + _alternating_history(4, "y" * 5000)
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(return_value=_summarize_response("summary"))

        session = ChatSession(ChatSessionConfig(llm_client=mock_llm, initial_history=history))
        await session._summarize_history()

        mock_llm.summarize.assert_not_called()
        assert session.last_compaction is None
        assert session.history == history

    async def test_prior_summary_excluded_from_new_material_measurement(self):
        """A leading prior-summary entry doesn't count as "new" — if the
        actually-new old turns are negligible next to what stays verbatim,
        skip even though the prior summary itself is large."""
        prior_summary = _msg("user", f"{_COMPACTED_MARKER}\n" + ("z" * 5000))
        new_old_turns = _alternating_history(4, "ok")[1:]  # tiny "new" material
        recent_turns = _alternating_history(4, "y" * 5000)
        history = [prior_summary, *new_old_turns, *recent_turns]
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(return_value=_summarize_response("summary"))

        session = ChatSession(ChatSessionConfig(llm_client=mock_llm, initial_history=history))
        await session._summarize_history()

        mock_llm.summarize.assert_not_called()
        assert session.last_compaction is None

    async def test_runs_when_new_material_is_substantial(self):
        """Sanity check for the guard's threshold: same shape as the skip
        test above, but the new old turns are large enough to be worth it."""
        prior_summary = _msg("user", f"{_COMPACTED_MARKER}\nprior")
        new_old_turns = _alternating_history(4, "x" * 5000)[1:]
        recent_turns = _alternating_history(4, "y" * 100)
        history = [prior_summary, *new_old_turns, *recent_turns]
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(return_value=_summarize_response("## Goal\nupdated summary"))

        session = ChatSession(ChatSessionConfig(llm_client=mock_llm, initial_history=history))
        await session._summarize_history()

        mock_llm.summarize.assert_called_once()
        assert session.last_compaction is not None


class TestEmptySummaryRetry:
    async def test_failed_ruled_out_heading_accepted(self):
        history = _alternating_history(10, "x" * 2000)
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(
            return_value=_summarize_response("## Failed / Ruled Out\n- Old query returned 404")
        )

        session = ChatSession(ChatSessionConfig(llm_client=mock_llm, initial_history=history))
        ok = await session._summarize_history()

        assert ok is True
        mock_llm.summarize.assert_called_once()
        assert session.last_compaction is not None
        assert "Failed / Ruled Out" in session.last_compaction["summary"]

    async def test_empty_first_summary_retries_once_and_recovers(self):
        history = _alternating_history(10, "x" * 2000)
        mock_llm = make_mock_llm()
        mock_llm.max_tokens = 32768
        mock_llm.summarize = AsyncMock(
            side_effect=[
                LLMResponse(content="", stop_reason="end_turn", usage=Usage(input_tokens=10, output_tokens=0)),
                _summarize_response("## Goal\nrecovered summary"),
            ]
        )

        session = ChatSession(ChatSessionConfig(llm_client=mock_llm, initial_history=history))
        ok = await session._summarize_history()

        assert ok is True
        assert mock_llm.summarize.call_count == 2
        assert mock_llm.summarize.call_args_list[1].kwargs["max_tokens"] == 8192
        assert session.last_compaction is not None
        assert "recovered summary" in session.last_compaction["summary"]

    @pytest.mark.parametrize("stop_reason", ["content_filter", "refusal"])
    async def test_safety_refusal_summary_does_not_retry(self, stop_reason):
        history = _alternating_history(10, "x" * 2000)
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(
            return_value=LLMResponse(content="", stop_reason=stop_reason, usage=Usage(input_tokens=10, output_tokens=0))
        )

        session = ChatSession(ChatSessionConfig(llm_client=mock_llm, initial_history=history))
        ok = await session._summarize_history()

        assert ok is False
        mock_llm.summarize.assert_called_once()

    async def test_last_resort_keeps_marker_fallback_when_retry_raises(self):
        history = _alternating_history(10, "x" * 2000)
        mock_llm = make_mock_llm()
        mock_llm.summarize = AsyncMock(
            side_effect=[
                LLMResponse(content="", stop_reason="end_turn", usage=Usage(input_tokens=10, output_tokens=0)),
                RuntimeError("transient upstream 503"),
            ]
        )

        session = ChatSession(ChatSessionConfig(llm_client=mock_llm, initial_history=history))
        ok = await session._summarize_history(last_resort=True)

        assert ok is True
        assert mock_llm.summarize.call_count == 2
        assert session.last_compaction is None
        assert any("No summary of them is available." in str(m.get("content", "")) for m in session.history)

    @pytest.mark.parametrize(
        ("client_cap", "expected_first", "expected_retry"),
        [
            (4096, 4096, 4096),
            (32768, 8192, 16384),
        ],
    )
    async def test_truncated_empty_retry_budget_respects_client_cap(
        self, client_cap, expected_first, expected_retry
    ):
        history = _alternating_history(10, "x" * 2000)
        mock_llm = make_mock_llm()
        mock_llm.max_tokens = client_cap
        mock_llm.summarize = AsyncMock(
            side_effect=[
                LLMResponse(
                    content="",
                    stop_reason="max_tokens",
                    usage=Usage(input_tokens=10, output_tokens=expected_first),
                ),
                _summarize_response("## Goal\nrecovered after truncation"),
            ]
        )

        session = ChatSession(ChatSessionConfig(llm_client=mock_llm, initial_history=history))
        ok = await session._summarize_history()

        assert ok is True
        assert mock_llm.summarize.call_count == 2
        assert mock_llm.summarize.call_args_list[0].kwargs["max_tokens"] == expected_first
        assert mock_llm.summarize.call_args_list[1].kwargs["max_tokens"] == expected_retry
