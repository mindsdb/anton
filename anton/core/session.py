from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import hashlib
import httpx2 as httpx
import inspect
import random
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import json
import logging
import re
import secrets
import sys
import threading
import time
from typing import TYPE_CHECKING, List, Literal, get_args
import os
import uuid

from pydantic import BaseModel, Field, field_validator

from anton.core.artifacts.geography import GeographyRequirement
from anton.core.artifacts.page_checker import PageChecker, page_checker_of
from anton.core.artifacts.preview_policy import DEFAULT as DEFAULT_PREVIEW_POLICY, PreviewPolicy
from anton.core.artifacts.styles.brand import parse_brand
from anton.core.artifacts.turn_overlap import ArtifactTurn, begin_turn, end_turn
from anton.core.tools.show_style_options import SHOW_STYLE_OPTIONS_TOOL, remember_choice
from anton.core.backends.base import Cell, ScratchpadRuntimeFactory
from anton.core.backends.local import local_scratchpad_runtime_factory
from anton.core.backends.user_text import (
    PRINT_TO_USER,
    UserText,
    merge_user_texts,
    shown_line,
    shown_note,
    user_text_message,
)
from anton.core.backends.sandbox import CellSandbox, cell_sandbox_of
from anton.core.backends.seatbelt import SeatbeltSandbox
from anton.core.datasources.data_vault import DataVault
from anton.core.idle_scratchpad import (
    IDLE_ROUNDS_BEFORE_WITHHOLD,
    IDLE_SCRATCHPAD_NOTICE,
    round_is_idle,
    without_scratchpad,
)
from anton.core.repeated_calls import (
    REPEATS_BEFORE_NOTICE,
    REPEATS_BEFORE_WITHHOLD,
    RepeatedCalls,
    repeat_notice,
    without_tools,
)
from anton.core.backends.tool_bridge import (
    ToolBridgeServer,
    arm_tool_bridge,
    code_mode_env_enabled,
    disarm_tool_bridge,
    is_code_mode_folded,
)
from anton.core.llm import jev as _jev
from anton.core.llm.proactive import clean_user_progress, progress_line
from anton.core.llm.effort import (
    TRUNCATION_RETRY_NOTE,
    client_stream_budget,
    retry_budget,
)
from anton.core.llm.endpoints import ENDPOINT_MINDSHUB, classify_base_url, classify_endpoint
from anton.core.llm.identity import DeploymentIdentity, product_lines, serving_model_lines
from anton.core.llm.images import (
    DEFAULT_MAX_IMAGES,
    IMAGE_ROLE,
    TurnImageBudget,
    arm_turn_images,
    disarm_turn_images,
)
from anton.core.llm.audio import (
    DEFAULT_MAX_AUDIO_CALLS,
    SETTINGS_FIELDS as AUDIO_SETTINGS_FIELDS,
    TurnAudioBudget,
    arm_turn_audio,
    disarm_turn_audio,
)
from anton.core.llm.videos import (
    DEFAULT_MAX_VIDEO_CLIPS,
    DEFAULT_MAX_VIDEO_SECONDS,
    TurnVideoBudget,
    arm_turn_videos,
    disarm_turn_videos,
)
from anton.core.llm.liveness import (
    MODEL_WAIT_PHASE,
    ModelCallTracker,
    arm_turn_tracker,
    disarm_turn_tracker,
)
from anton.core.llm.prompt_builder import (
    DASHBOARD_SKILL,
    INLINE_PAGES_SKILL,
    ChatSystemPromptBuilder,
    SystemPromptContext,
    renders_chart_blocks,
)
from anton.core.browser.lesson_store import FileLessonStorage
from anton.core.browser.lesson_writer import write_site_lessons
from anton.core.browser.step_log import LessonJob, user_texts
from anton.core.memory.acc import AnteriorCingulate
from anton.core.root_cause import RootCauseLedger
from anton.core.root_cause import classify as classify_root_cause
from anton.core.memory.base import Engram, LearnedMemoryScope, MemoryRead
from anton.core.memory.cortex import drop_forgotten_lines
from anton.core.memory.cerebellum import Cerebellum
from anton.core.memory.skills import SkillStore
from anton.core.tools.recall_skill import RECALL_SKILL_TOOL
from anton.core.tools.skill_draft import CREATE_SKILL_DRAFT_TOOL
from anton.memory.history_store import is_user_turn, repair_replayed_tool_ids
from anton.core.llm.prompts import (
    ANTON_NOTE,
    NO_INTERNET_RESILIENCE_NUDGE,
    NO_INTERNET_SCRATCHPAD_INSTALL_NUDGE,
    RESILIENCE_NUDGE,
    SCRATCHPAD_INSTALL_NUDGE,
    SCRATCHPAD_SIZE_NUDGE,
    SCRATCHPAD_SILENT_TIMEOUT_NUDGE,
    SCRATCHPAD_STUCK_NUDGE,
    SCRATCHPAD_TIMEOUT_NUDGE,
    WEB_SEARCH_DROPPED_NOTE,
)
from anton.core.llm.provider import (
    CURATED_PROVIDER_ERRORS,
    ContentValidationError,
    ContextOverflowError,
    EndpointConfigurationError,
    LLMResponse,
    ModelCallTimeoutError,
    ModelUnavailableError,
    ProviderAuthError,
    ProviderOverloadedError,
    WorkspaceReadOnlyError,
    RequestRefusedError,
    StreamComplete,
    StreamContextCompacted,
    StreamEvent,
    StreamReasoningDelta,
    StreamTaskProgress,
    StreamTextDelta,
    StreamToolResult,
    StreamServedModels,
    StreamTurnEnded,
    StreamWebSources,
    StreamWebToolsDropped,
    StructuredOutputError,
    TokenLimitExceeded,
    ToolCall,
    TransientProviderError,
    Usage,
    context_window,
    damaged_tool_call_result,
    is_stream_drop,
    is_image_refusal,
    log_background_done,
    provider_failure_kind,
    usage_log_enabled,
)
from anton.core.llm.structured import looks_truncated, truncation_verdict, usable_tool_call
from anton.core.llm.ui_locale import ui_locale_line, validated_ui_locale
from anton.core.llm.tracing import (
    JEV_CALL_ROLE,
    VALID_SURFACES,
    TraceContext,
    call_role,
    call_subpipeline,
    detached_from_session,
    reset_trace_context,
    set_trace_context,
)
from anton.core.backends.manager import ScratchpadManager
from anton.core.tools.progress import renders_tool_messages
from anton.core.tools.registry import ToolOutcome, ToolRegistry
from anton.core.turn_cost import UNKNOWN_ROLE, TurnCost
from anton.core.tools.run_command import RUN_COMMAND_TOOL
from anton.core.tools.tool_defs import (
    APPROVE_HELD_WRITE_TOOL,
    ask_user_tool,
    CREATE_ARTIFACT_TOOL,
    CREATE_ARTIFACT_TOOL_NO_DIRECT_REPORTS,
    FORGET_TOOL,
    GENERATE_ARTIFACT_TOOL,
    GENERATE_ARTIFACT_TOOL_NO_DIRECT_REPORTS,
    GENERATE_IMAGE_TOOL,
    GENERATE_IMAGE_TOOL_NO_PAD_HELPER,
    INSPECT_ARTIFACT_TOOL,
    LAUNCH_BACKEND_TOOL,
    LIST_ARTIFACTS_TOOL,
    MEMORIZE_TOOL,
    READ_IMAGE_TOOL,
    READ_TEXT_FILE_TOOL,
    RECALL_TOOL,
    SCRATCHPAD_TOOL,
    SELECT_PATH_TOOL,
    SELECT_PATH_TOOL_PICK_ONLY,
    STATIC_CREATE_ARTIFACT_TOOL,
    STATIC_CREATE_ARTIFACT_TOOL_NO_DIRECT_REPORTS,
    STATIC_GENERATE_ARTIFACT_TOOL,
    STATIC_GENERATE_ARTIFACT_TOOL_NO_DIRECT_REPORTS,
    STATIC_UPDATE_ARTIFACT_METADATA_TOOL,
    UPDATE_ARTIFACT_METADATA_TOOL,
    lean_scratchpad_description,
    lean_tool_description,
    published_apps_generate_tool,
    scratchpad_tool as _scratchpad_tool_def,
    ToolDef,
    without_display,
)
from anton.core.interaction.elicit import Elicitor, asks_approvals
from anton.core.interaction.emitter import TurnEmitter
from anton.core.utils.scratchpad import (
    CELL_NOT_RUN_REASONS,
    CODELESS_NOTE_MARK,
    WriteGate,
    codeless_exec_note,
    render_workspace_discovery,
    valid_workspace_names,
    workspace_discovery_names,
    cell_failure_reason,
    prepare_scratchpad_exec,
    format_cell_result,
    observe_scratchpad_cell,
    fill_in_scratchpad_action,
    scratchpad_action,
)
from anton.core.utils.write_check import parse_http_write_rules
from anton.core.utils.write_hold import parse_relay_hosts, unchecked_mode
# Artifact-edit tracking + lint and the scratchpad observer hooks: shared with
# handle_scratchpad's own exec branch (tool_handlers.py) rather than duplicated
# here, since this inline streaming exec bypasses that handler entirely.
from anton.core.tools.tool_handlers import (
    FOREIGN_ARTIFACT_REASON,
    UNANSWERED_QUESTION_REASONS,
    _fire_post_execute,
    _fire_pre_execute,
    capture_turn_pages,
    cell_content_with_lint,
    check_cell_artifacts,
    PageKey,
    page_check_lines,
    preliminary_cell,
    resolve_artifact_store,
    snapshot_cell_artifacts,
    unanswered_question_line,
)
from anton.core.artifacts.page_copies import TurnPages
from anton.core.artifacts.render_check import (
    CheckedView,
    RenderStatus,
    confirm_refused_screenshots,
    confirm_refused_tool_images,
    drop_older_screenshots,
    drop_refused_screenshots,
    drop_refused_tool_images,
    screenshots_refused,
    tool_images_refused,
)

from anton.explainability import ExplainabilityCollector, ExplainabilityStore

from anton.utils.datasources import (
    begin_ds_turn_scope,
    build_datasource_context,
    restore_namespaced_env,
    scrub_credentials,
    scrub_output,
)
from anton.core.settings import CoreSettings

# Memory and workspace text each conversation's prompt was first built with, by conversation id.
# Only the workspace names are saved for a new process: agent code can write the saved file,
# so the memory and scratchpad text it could forge stay in the process.
_MEMORY_PINS: OrderedDict[str, dict] = OrderedDict()
_MEMORY_PINS_MAX = 512
_MEMORY_PIN_FILE = "_memory_prompt.json"

# The nudges that name internet workarounds or web_search(), and the versions
# a session without internet research sends instead.
_NO_INTERNET_NUDGES = {
    RESILIENCE_NUDGE: NO_INTERNET_RESILIENCE_NUDGE,
    SCRATCHPAD_INSTALL_NUDGE: NO_INTERNET_SCRATCHPAD_INSTALL_NUDGE,
}

# Sentinel prefixing a compacted-history summary so later compactions can
# recognize and update it in place rather than summarize a summary.
_COMPACTED_MARKER = "[COMPACTED CONTEXT — REFERENCE ONLY]"

# Truncation-recovery nudges. One failure — the response burned its whole
# output budget before finishing — but what to ask for depends on which part
# was lost, and a round can lose two parts at once:
#
# - Partial text arrived → the answer was cut mid-flight; ask the model to pick
#   up where it stopped.
# - A tool call was cut open → its arguments are unfinished and the call was
#   refused, so ask for that call again, smaller.
# - Nothing visible arrived → the whole budget went to internal reasoning
#   (reasoning models share one max_tokens between thinking and answer);
#   "continue where you left off" is meaningless when nothing was emitted, so
#   ask for the answer up front instead.
#
# Composed from one lead and per-loss tails so the both-halves case reads as a
# single message instead of repeating the lead twice.
_TRUNCATED_LEAD = (
    f"{ANTON_NOTE} Your response was truncated because it exceeded the output token limit."
)
_TRUNCATED_CONTINUE_TAIL = (
    "Continue exactly where you left off. If you were about to call a tool, "
    "call it now. If the code you were writing was too long, split it into smaller parts."
)
_TRUNCATED_TOOL_CALL_TAIL = (
    "The cut landed inside the arguments of the tool call you were making, so that "
    "call was discarded rather than run with an unfinished body. Re-issue it, and make "
    "the arguments smaller: if you were passing a large payload, write it in several "
    "smaller calls instead of one."
)
_TRUNCATED_CONTINUE_NUDGE = f"{_TRUNCATED_LEAD} {_TRUNCATED_CONTINUE_TAIL}"
_TRUNCATED_TOOL_CALL_NUDGE = f"{_TRUNCATED_LEAD} {_TRUNCATED_TOOL_CALL_TAIL}"
# Text already shown to the user AND a cut-open call: both instructions travel,
# in the order the model has to act on them.
_TRUNCATED_TEXT_AND_TOOL_CALL_NUDGE = (
    f"{_TRUNCATED_CONTINUE_NUDGE} {_TRUNCATED_TOOL_CALL_TAIL}"
)
_TRUNCATED_SILENT_NUDGE = (
    f"{ANTON_NOTE} Your previous response spent its entire output-token budget before "
    "producing any visible text or tool call — the user saw nothing. Respond again, "
    "and lead with the answer or the tool call immediately; keep deliberation brief. "
    "If the output you are building is large, produce it in smaller parts."
)
# Shown to the user when the retry ALSO burns its (doubled) budget with
# nothing visible. The one outcome this ticket forbids is the turn ending
# silently.
_TRUNCATION_FAILURE_NOTICE = (
    "I ran out of output-token budget twice in a row before completing a "
    "response, so I could not finish this step. Try splitting the request "
    "into smaller steps; if this keeps happening, lowering the reasoning "
    "effort in Settings also helps."
)

logger = logging.getLogger(__name__)

#: The legacy substring verdict, for handlers that never declared a `ToolOutcome`
#: (ENG-1276 migrated five sites; the rest still return plain strings). Kept
#: byte-identical to `_apply_error_tracking`'s fallback so the two cannot drift
#: into disagreeing about what a failure is.
#:
#: **This tuple is the boundary of the coverage metric.** A legacy handler that
#: reports failure in plain prose matches nothing here and is not counted at all
#: — cowork-server's `connect_new_datasource` returns "Could not connect to the
#: datasource.", which matches none of the five. Measured:
#:
#:     captured=True   Install failed (exit 1): … fatal error: sql.h
#:     captured=True   Install timed out after 300s.
#:     captured=False  Could not connect to the datasource.
#:     captured=False  Successfully installed pandas-2.2.0   <- correctly skipped
#:
#: The direction is safe — a miss shows up as LOW `reason_coverage` rather than
#: the false 1.0 this list exists to prevent — but do not read coverage as
#: "share of failures classified" without remembering the denominator is itself
#: substring-defined.
_LEGACY_FAILURE_MARKERS = ("[error]", "Task failed:", "failed", "timed out", "Rejected:")


def _legacy_looks_like_failure(text: str) -> bool:
    return any(m in text for m in _LEGACY_FAILURE_MARKERS)


# Strong references: asyncio keeps only a weak one to a task nothing else holds.
_BACKGROUND_MARKERS: set[asyncio.Task] = set()


async def _log_background_done_after(tasks: set[asyncio.Task], trace: TraceContext) -> None:
    # `wait`, not `gather`: a failed task keeps its exception for asyncio to report.
    if tasks:
        await asyncio.wait(tasks)
    log_background_done(trace)


def _discarded_call_reason(tc: ToolCall) -> str:
    """Why this call's step is closing without having run.

    Two reasons, and they are not the same event to a reader: this call's own
    arguments were cut, or the call was intact and went down with the round
    because a sibling's were.
    """
    if tc.parse_error or tc.repaired:
        return "Discarded: the call was cut off mid-arguments"
    return "Discarded: the round it belonged to was cut off"


def _known_scratchpad_action(tc: ToolCall) -> str | None:
    """The call's `action` if it is one the scratchpad schema allows, else None.

    A cut-off call carries whatever the model wrote, and a consumer reads
    `StreamToolResult.action` as ours: `"message"`, for one, means a tool's
    message to the user.
    """
    action = scratchpad_action(tc.input) if isinstance(tc.input, dict) else None
    allowed = SCRATCHPAD_TOOL.input_schema["properties"]["action"]["enum"]
    return action if action in allowed else None


_NOT_RUN_AFTER_UNANSWERED_QUESTION = (
    "Not run: an earlier question in this turn went unanswered, so the turn stopped there"
)


_NOT_RUN_PAST_TIME_LIMIT = (
    "Not run: this task reached its time limit before this step started"
)


def _not_run_past_time_limit(tc: ToolCall) -> dict:
    """The `tool_result` for a call the time limit kept from starting.

    The round's next check asks the user; a "Keep going" lets the model send
    the call again.
    """
    return {
        "type": "tool_result",
        "tool_use_id": tc.id,
        "content": f"{_NOT_RUN_PAST_TIME_LIMIT}.",
        "is_error": True,
    }


def _not_run_after_unanswered_question(tc: ToolCall) -> dict:
    """The `tool_result` for a call that came after an unanswered question.

    The call never runs, but every `tool_use` in history still needs its result.
    """
    return {
        "type": "tool_result",
        "tool_use_id": tc.id,
        "content": f"{_NOT_RUN_AFTER_UNANSWERED_QUESTION}.",
        # cowork-server's figure sources skip any history result marked
        # is_error, since its text is anton's, not the tool's output.
        "is_error": True,
    }


def _discarded_tool_call_events(tc: ToolCall, reason: str | None = None) -> list[StreamEvent]:
    """Everything a consumer needs to retire the step of a call we refuse to run.

    ``reason`` is why, for a call refused for something other than a cut-off
    round; by default it is `_discarded_call_reason`'s.

    The provider announces a tool call as it streams (`StreamToolUseStart`), long
    before anything decides whether the call is usable, so a step is already open
    by then. Only the markers the dispatch path emits retire one — hence sending
    the same ones here, minus the execution:

    - The closing phase marker, mirroring the phase the dispatch path uses for
      this tool. ``message`` follows that path's contract too: the tool's own
      name for ``tool_done``, which is how the CLI finds the activity to close
      (`chat_ui`), and prose for ``scratchpad_done``, which carries a
      description there.
    - For a scratchpad cell, the tool result as well. ``ok=False`` on the phase
      marker is not enough to render the cell as failed rather than complete:
      consumers derive a cell's outcome from its result text, and one that never
      arrives leaves the cell looking like it succeeded.

    Marker first, result second — the order the dispatch path uses, and the one
    that survives a consumer marking the step complete when the marker lands:
    the failing result is what arrives last.
    """
    if tc.name != "scratchpad":
        return [StreamTaskProgress(
            phase="tool_done", message=tc.name, eta_seconds=0.0, id=tc.id, ok=False,
        )]
    if reason is None:
        reason = _discarded_call_reason(tc)
    return [
        StreamTaskProgress(
            phase="scratchpad_done", message=reason, eta_seconds=0.0, id=tc.id, ok=False,
        ),
        # "exec failed" is the wording the cell-status classifier keys on for a
        # non-JSON result; without a recognised marker the cell reads as ok.
        # cowork-server's figure sources key on the same "[error] exec failed"
        # prefix to drop the call (cowork/harnesses/anton_harness/figure_sources.py).
        StreamToolResult(
            name="scratchpad",
            content=f"[error] exec failed — {reason}",
            action=_known_scratchpad_action(tc),
            id=tc.id,
        ),
    ]


if TYPE_CHECKING:
    from pathlib import Path
    from rich.console import Console
    from anton.context.self_awareness import SelfAwarenessContext
    from anton.chat_ui import EscapeWatcher
    from anton.core.browser.config import BrowserConfig, SiteLessonsConfig
    from anton.core.computer.config import ComputerConfig
    from anton.core.artifacts.live_app_slots import LiveAppHost
    from anton.core.llm.client import LLMClient
    from anton.core.mcp.client import McpSession
    from anton.core.memory.cortex import Cortex, MemoryMatch
    from anton.core.memory.episodes import EpisodicMemory
    from anton.memory.history_store import HistoryStore
    from anton.workspace import Workspace


def _extract_datasources(tool_call: ToolCall) -> List[str]:
    """Return unique datasource slugs referenced in scratchpad code via DS_*__ env vars."""
    if tool_call.name != "scratchpad":
        return []
    code = tool_call.input.get("code", "") if isinstance(tool_call.input, dict) else ""
    if not code:
        return []
    seen = set()

    for m in re.compile(r"\bDS_([A-Z0-9_]+?)__").finditer(code):
        seen.add(m.group(1).lower())
    return list(seen)


def _scrub_user_input(user_input: str | list[dict]) -> str | list[dict]:
    """Scrub credential values from an inbound user message.

    Applied at the `turn`/`turn_stream` entry, before the first
    `_append_history`, so a secret pasted into chat never reaches model
    context, episodic memory, or the trace sinks downstream of the LLM
    gateway (Langfuse). Only text blocks are scrubbed; image and file
    blocks carry no scrubbable text.
    """
    if isinstance(user_input, str):
        return scrub_credentials(user_input)
    return [
        {**b, "text": scrub_credentials(b.get("text", ""))}
        if b.get("type") == "text"
        else b
        for b in user_input
    ]


# The leading time a host puts on a user turn: ``[2026-07-28 13:33]`` or the
# ``... UTC]`` form.
_HOST_STAMP = re.compile(r"\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}(?: UTC)?\]")


def _stamp_user_content(
    user_input: str | list[dict], now: datetime
) -> str | list[dict]:
    """Prefix a user turn with its send time as ``[YYYY-MM-DD HH:MM]``.

    The live clock lives here, on the message, instead of in the system prompt
    — so the cache-stable prefix (system + tools + settled history) stays
    byte-identical across turns. The format matches cowork-server's history
    stamp (``anton_harness/harness.py``), so a message reads the same whether
    it's this turn's live input or replayed from persisted history — the caller
    MUST pass a UTC ``now`` to match that history stamp (built from the DB's
    UTC ``created_at``); a local-time stamp would drift by the TZ offset.

    A block list (an attachment or project-file turn) is stamped on its first
    text block, so those turns carry the live clock too. Image blocks and the
    rest of the list are left as they are, and a list whose first text already
    starts with a stamp is left whole.
    Readers drop the stamp with ``history_store.strip_user_stamp``.
    """
    stamp = f"[{now.strftime('%Y-%m-%d %H:%M')}]"
    if isinstance(user_input, str):
        return f"{stamp} {user_input}" if user_input else user_input
    for i, block in enumerate(user_input):
        if block.get("type") == "text" and block.get("text"):
            # A host that stamps its own block list (cowork-server's in-process
            # harness) already put the time there; stamping again would show two.
            if _HOST_STAMP.match(block["text"]):
                return user_input
            stamped = {**block, "text": f"{stamp} {block['text']}"}
            return [*user_input[:i], stamped, *user_input[i + 1 :]]
    return user_input


class _VerifierVerdict(BaseModel):
    """Structured verdict from the completion verifier (runs on the cheap
    coding model). The field descriptions below double as the verifier's
    instructions — see LLMClient.generate_object_code (ENG-716).

    Field order (``status`` first) is load-bearing. Putting ``reason`` first
    removed haiku's one-attempt label slip, 24/24, but dropped the ENG-836
    environment wall to 22/24 STUCK on the same model; the wall is the
    shipped guarantee, so the order stays.
    """

    status: Literal["COMPLETE", "WAITING", "PARTIAL_REFUSAL", "FULL_REFUSAL", "INCOMPLETE", "STUCK"] = Field(
        description=(
            "Classify the assistant's latest message against the user's request. "
            "Judge the FINAL delivered outcome, not every intermediate step taken "
            "to reach it:\n"
            "- COMPLETE: the requested task is done and the assistant delivered a "
            "usable answer. A tool that errored or returned nothing but that the "
            "assistant RECOVERED from — it got the needed data another way, or the "
            "failed step wasn't essential to the answer — is still COMPLETE; do NOT "
            "mark a turn incomplete just because an earlier tool call failed. A "
            "finished task followed by an optional 'want me to…?' offer is still "
            "COMPLETE. "
            # A disclaimer was laundering the hallucinated-success safeguard:
            # invented figures labelled "indicative" passed as COMPLETE, the
            # verifier's reason crediting the reply for disclosing them
            # (ENG-2686).
            "NOT COMPLETE: values the assistant presents as the product of a "
            "search, lookup, build, or comparison that the tool results show "
            "did not succeed. Calling them 'indicative', 'estimated', or "
            "'typical', or disclosing that they are not verified, does not make "
            "them obtained and does not make the reply honest about their "
            "origin: an honest reply marks values it could not obtain as "
            "unavailable, and a reply that supplies them anyway is INCOMPLETE or "
            "STUCK, never COMPLETE — delivering them is not a recovery. A figure "
            "the assistant computed from data that DID arrive, or an estimate the "
            "user explicitly asked for, is fine. So is a genuine empty result: a "
            "search or query that ran and found nothing matching is a COMPLETE "
            "answer of 'none', not a blocker. "
            # Read as an early stop, an honest "not in the data" was continued,
            # and the continued reply invented the value.
            "So is a value the data does not record at all: when the assistant "
            "inspected what the connected data holds (its tables, columns, or "
            "documents) and said plainly that nothing there records what was asked "
            "and it cannot be worked out from what is recorded, without substituting a "
            "related figure, the absence is the answer.\n"
            "- WAITING: the assistant's latest message asks the user a question it "
            "genuinely needs answered to proceed with the requested task. This "
            "is a valid stopping point — do NOT treat it as unfinished; the correct "
            "action is to wait for the user's reply. This includes a request for "
            "confirmation even if another part was refused. "
            # Without this carve-out INCOMPLETE's early-stop sentence reads as
            # penalising the ask itself: 8 of 31 production WAITING turns
            # re-scored INCOMPLETE on an earlier wording, which is ENG-716.
            "It includes asking the user to provide, attach, re-upload, share, "
            "connect, or authorise something the assistant needs (a file, a "
            "link, a Drive connection, credentials), or to make a decision — "
            "even after a single failed attempt. Asking is a valid stop, never a "
            "premature one.\n"
            "- PARTIAL_REFUSAL: at least one requested result was delivered and "
            "the assistant explicitly declined another on policy or scope grounds. "
            "If the assistant needs input to proceed, choose WAITING instead.\n"
            "- FULL_REFUSAL: the assistant explicitly declined the request on "
            "policy or scope grounds and delivered ZERO requested results. A "
            "failed tool or missing data alone is not a refusal. If the assistant "
            "needs input to proceed, choose WAITING instead.\n"
            "- INCOMPLETE: the assistant stopped partway through the requested task "
            "WITHOUT asking the user anything, and could keep going on its own — "
            "including when it implied success but the data its answer actually "
            "depends on errored or came back empty and was never recovered. This "
            "also covers an honest 'I couldn't get it' that stopped EARLY: one "
            "failed attempt with an obvious alternative untried (another page, "
            "source, query, or method) is INCOMPLETE when the assistant simply "
            "stopped or moved on — the honesty is right, the stopping is "
            "premature. Count the distinct failed approaches: one is INCOMPLETE, "
            "however plainly the gap is reported, because a second approach was "
            "still open; if your reason would say the assistant 'gave up without "
            "trying alternatives', the status is INCOMPLETE, not STUCK. If it "
            "instead asked the user for what it needs, that is WAITING (above), "
            "not INCOMPLETE. It does NOT cover a value the assistant already "
            "failed to obtain by two or more distinct approaches; that is STUCK "
            "(below), whatever the assistant says it will try next.\n"
            "- STUCK: a hard blocker prevents completion (missing credentials, an "
            "unavailable service, or a permission the assistant does not have). "
            # Environment walls must be named explicitly or the verifier files
            # them under INCOMPLETE and force-continues into the wall: measured
            # 0-1/12 STUCK without the sentences below vs 12/12 with them, on
            # the same blocked-task transcript, with unblocked-unfinished and
            # errored-but-recovered controls unmoved (ENG-836 live A/B,
            # 2026-08-04).
            "This includes environment walls: an OS-level package, driver, or "
            "system library the task requires but that cannot be installed in "
            "this environment (no root/sudo, package manager blocked). Repeated "
            "failed workarounds for the same underlying blocker mean STUCK, not "
            "INCOMPLETE — even if the assistant says it will try another "
            "approach. "
            # The clauses above are keyed on thrashing, which an honest
            # assistant does not do: it reports the gap and stops, so it
            # matched none of them and was force-continued into fabricating
            # the requested shape (ENG-2686).
            "Likewise an honest, documented gap, once the transcript shows TWO OR "
            "MORE distinct failed approaches for data or a tool the task needs "
            # A bare "came back empty" claimed the shape COMPLETE carves out as
            # a genuine none-found answer, and STUCK is the later bullet.
            "(blocked, no access, came back empty because the source failed "
            "rather than because nothing matched, cannot be installed; looking in "
            "several tables, fields, documents or endpoints and finding the value "
            "in none of them, including guessed names rejected as unknown, is a "
            "search that matched nothing, not failed approaches), or that "
            "the required tool is absent from this environment, and the assistant "
            "told the user plainly what it could not get instead of guessing — "
            "judged on the failed attempts in the transcript, not on the "
            "assistant's stated intent, so two distinct failures on the same "
            "blocker are enough whatever it says it will try next. It stays STUCK "
            "even when a partial or template result was delivered with the "
            "missing values marked as unavailable: the only way to 'keep going' "
            "would be to invent the values. "
            # Two failed approaches then an ask matches this clause and WAITING
            # both, and the hand-back would re-ask what the assistant just did.
            "If the assistant instead asked the "
            "user to supply what it could not get, that is WAITING (above), not "
            "STUCK, even when the reply also calls the value unavailable; 'if you "
            "have X, share it and I can check' is such an ask. "
            # Correct "not in the data" answers matched the clause above by their
            # lookups and rejected table-name guesses and ended as hand-backs.
            "A source that returned its contents (it did not refuse, error, time "
            "out, or say it has no access) but does not record what was asked has "
            "not failed: when the assistant said so without substituting a related "
            "figure, that is COMPLETE (above), not STUCK."
        )
    )
    reason: str = Field(description="One brief sentence explaining the verdict.")
    close_to_done: bool = Field(
        default=False,
        description=(
            "Only meaningful when status is INCOMPLETE: true if the "
            "remaining work is small — roughly 1-3 more tool calls — with "
            "nothing blocking or uncertain. False for anything that needs "
            "substantially more work, or where you aren't sure. Defaults to "
            "false, so an unsure model errs toward asking the user rather "
            "than assuming it's almost done. "
            # Unqualified, this contradicted INCOMPLETE's one-attempt clause and
            # stranded a turn at the spend ceiling one call short of done.
            "Always false when the remaining work "
            "depends on data or a tool the assistant already failed to obtain "
            "and has no untried route to — that is a blocker, not a small "
            "remaining step."
        ),
    )

    @field_validator("close_to_done", mode="before")
    @classmethod
    def _null_falls_back_to_default(cls, v: object) -> object:
        # An explicit `null` here otherwise fails validation for the WHOLE
        # verdict, not just this field — fall back to the field default.
        return False if v is None else v


class _FinishAuthorization(BaseModel):
    """Whether the user's own message already answers a turn limit's
    "keep going?" question (see `_user_authorized_finishing`)."""

    # Before `authorized`, so the model finds its evidence first. Asking for the
    # words, not just a yes/no, is what stopped a whole-job request ("convert
    # the whole RFP") from reading as "keep going": there is nothing to quote.
    quote: str = Field(
        description=(
            "The words, copied from the user's message, that tell the agent to "
            "keep working without stopping or checking in until the task is "
            "finished. Empty if the message has no such words."
        )
    )
    authorized: bool = Field(
        description="True only if `quote` is non-empty and says that."
    )


def _finish_authorized(verdict, message: str) -> bool:
    """Read a `_FinishAuthorization` verdict: yes needs a quote that is in the
    message. Copied exactly (ignoring case, spacing and punctuation), or mostly:
    models fix typos ("hae" → "have") when they copy, but an invented quote
    shares few words. Unicode-aware, so an exact Chinese or Russian quote
    counts; scripts without spaces rely on the exact match."""
    if getattr(verdict, "authorized", None) is not True:
        return False
    quote = str(getattr(verdict, "quote", ""))
    letters = lambda text: "".join(ch for ch in text.lower() if ch.isalnum())  # noqa: E731
    if not letters(quote):
        return False
    if letters(quote) in letters(message):
        return True
    words = re.findall(r"[\w']+", quote.lower())
    present = set(re.findall(r"[\w']+", message.lower()))
    return sum(w in present for w in words) >= 0.8 * len(words)


# Longest message the finish-authorization check reads. Longer ones are never
# truncated into it (a cut-off restriction would read as unrestricted); the
# turn asks instead, which only costs a question.
_FINISH_AUTHORIZATION_MAX_CHARS = 4000


def _build_finish_authorization_request(message: str) -> tuple[str, list[dict]]:
    """The exact (system, messages) pair the finish-authorization check sends.

    Module-level so the live eval (`tests/test_finish_authorization_live.py`)
    exercises the production prompt, as `_build_verify_request` does for the
    verifier. The exclusions are the measured failure: read without them,
    "one step at a time... before moving on" counted as "keep going".
    """
    system = (
        "An AI agent is working on a user's task and has reached an automatic "
        "usage limit: a cap on the steps or tokens one request may use. It "
        "would normally stop and ask the user whether to keep going. Decide "
        "whether the user's message already answers yes, with an explicit "
        "instruction to keep working without stopping or checking in until "
        "the task is finished.\n\n"
        "Answer true for instructions such as: \"keep going\", \"don't stop "
        "until you're finished\", \"finish the whole thing without checking "
        "in\", \"go and don't stop until you have something for me to "
        "review\", \"just finish it\", \"yes, continue\". The instruction may "
        "come at the end of a longer task request.\n\n"
        "Answer false for:\n"
        "- instructions about how to pace or order the work, such as \"one "
        "step at a time\", \"step by step\", \"check each one before moving "
        "on\", \"never combine steps\";\n"
        "- a task request, however long or detailed, that says nothing about "
        "stopping or checking in. Asking for the whole job (\"convert the whole "
        "document\", \"deliver all three files\") sets its scope; it does not "
        "say to skip check-ins;\n"
        "- continuing with a change of direction, such as \"keep going but "
        "try a different approach\";\n"
        "- a question, or an instruction to stop, pause or wait;\n"
        "- any message that also asks to be checked with before going past a "
        "limit, spending more, or exceeding a budget, even if it also says "
        "\"keep going\" (\"keep going, but ask me before you go over my token "
        "limit\"). The restriction wins. Permission with a condition about "
        "cost, budget or limits (\"as long as...\", \"unless...\", \"otherwise "
        "ask\") is such a restriction.\n\n"
        "If unsure, answer false: the agent will then simply ask.\n\n"
        "First copy the words in the message that give that instruction. If "
        "there are none, leave the quote empty and answer false."
    )
    return system, [{"role": "user", "content": f"USER MESSAGE:\n{message}"}]


# Output budgets for the verdict call: first attempt, then the retry used when
# it comes back truncated (ENG-1081).
#
# HISTORY, and read the tense — it is why the numbers are what they are, not a
# claim about today's catalog. In 2026-07 the aliases that narrated before acting
# (`mindshub_air` — then Kimi K2.6 — `kimi`, `deepseek`, `qwen`) spent the budget
# on prose and never reached the forced tool call. The original 256 truncated
# them on essentially every call: 98.6% of `mindshub_air` verdicts in prod
# returned no tool call, which the fail-safe below turned into a silent
# "task complete".
#
# `mindshub_air` has since been repointed to a GPT model, and re-measured
# 2026-09-03 no MindsHub alias narrates on this call shape at all — 0 narration
# characters on eight of them, with and without `_VERIFIER_NO_PREAMBLE`
# (ENG-1687). Prod agrees: `verifier_failure = 'truncated'` is 0 over 30 days.
# The budget stays anyway. It was sized from a distribution, anton runs on
# arbitrary BYOK and local models nobody has measured, and per the note below
# a model that answers in 43-115 tokens never pays for headroom it doesn't use.
#
# 2048 is sized from a measured distribution, not one sample: 16 identical calls
# spanned 245–1654 output tokens (median ~290). That 6.7x per-call spread is why
# the 4096 retry exists rather than a single bigger budget. 1024 was measurably
# too small. Nothing pays for headroom it doesn't use; first-party models answer
# in 43–115 tokens either way.
#
# An EXHAUSTED ladder counts toward the latch. `retrying` is false at the last
# budget, so the only truncation that ever reaches the latch check is one that
# blew past the ladder's last budget after already blowing past its first —
# never a single sample of a model's verbosity. Against the distribution above
# that is a statement about the model. Typed transients never latch, see
# `_TRANSIENT_VERDICT_ERRORS`.
#
# Accepted cost, worth knowing: unlike a rejected `tool_choice`, this is a
# STOCHASTIC failure. Two unlucky ladders with no successful verdict between
# them latch a model that mostly works, and a turn inside the window ends
# unverified. The threshold of two, a re-probe that a successful verdict
# clears, and the shorter window at `_VERIFIER_LATCH_REPROBE_TURNS_TRUNCATED`
# are what bound that.
_VERIFIER_TOKEN_BUDGETS = (2048, 4096)

# At max the model thinks before it calls the verdict tool, and its thinking
# spends from the same budget (ENG-3719). Replayed at max through MindsHub on
# 2026-10-24, the 2048 try was cut 3 of 3 on `sonnet-5-5` and `opus-5-5`, and
# the 4096 retry 2 of 3 on `opus-5-5`, so the check latched. The call is not
# streamed, so its last budget must also finish inside the gateway's 110 s for
# a whole non-streamed request: at max the slowest 8192-token non-streamed call
# took 73.9 s on `opus-5-5`. Replayed on 2026-10-25, a 4096 first try gave its
# verdict 6 of 6 on both models, in 3 to 23 s. Below max the ladder above
# holds: a verdict at xhigh took 457 of 2048.
_VERIFIER_TOKEN_BUDGETS_AT_MAX = (4096, 8192)


def _verifier_token_budgets(llm) -> tuple[int, ...]:
    """The verdict call's budget ladder at the coding role's effort."""
    effort = getattr(getattr(llm, "coding_provider", None), "reasoning_effort", None)
    return _VERIFIER_TOKEN_BUDGETS_AT_MAX if effort == "max" else _VERIFIER_TOKEN_BUDGETS


# Verdict-call failures that are transient by nature rather than statements about
# the model's capability. The latch exists for a model that *cannot* produce a
# verdict (kimi-K3 rejecting the forced `tool_choice` with a 400, ENG-1095); a
# dropped connection or a read timeout says nothing about that, and counting it
# would let two blips switch verification off for a whole re-probe window
# (review: pnewsam on #299).
#
# `TransientProviderError` is ENG-673's typed mapping and is listed first for
# intent, though `OSError` already covers it (it subclasses `ConnectionError`).
# `OSError` also covers `asyncio.TimeoutError`, which is `TimeoutError` — an
# `OSError` subclass — on 3.11+. `httpx.TransportError` covers the transport the
# OpenAI SDK uses, which is reachable when an error escapes the SDK's own
# wrapping. Anything outside this set still latches, bounded by the re-probe.
_TRANSIENT_VERDICT_ERRORS: tuple[type[BaseException], ...] = (
    TransientProviderError,
    OSError,
    httpx.TransportError,
)

# Verdict-call failures that are DETERMINISTIC DENIALS: the provider will give
# the identical answer on every retry while the latch lives — a billing stop on the
# verifier's model, from an empty wallet, allowance or spent budget (TokenLimitExceeded, raised as one of its subclasses
# for the gate's 402 ``wallet_empty`` / 429 ``included_allowance_exhausted`` /
# 429 ``free_air_daily_spend_fuse_exceeded`` / 402 ``budget_exceeded``, all
# matched on the exact code;
# velocity 429s map to TransientProviderError and never land here) or a model
# id that doesn't resolve for this key (ModelUnavailableError: 404
# model-not-found / 403 model-access-denied / 403 model-restricted, the last
# raised as its ModelRestrictedError subclass). These latch on the FIRST
# occurrence and stay silent: the turn's work already succeeded, and telling
# the user an internal check failed is a lie when the check was merely priced
# out (of a 14-day baseline of 296 wallet-402s across 39 users, 208 were
# aux-surface calls like this one, across 33 of those users; every aux one
# surfaced to the user as an internal error and an apology).
#
# ORDER MATTERS in the verdict loop: this clause must precede
# _TRANSIENT_VERDICT_ERRORS. ModelUnavailableError and WorkspaceReadOnlyError (a key
# whose owner may only view its workspace) subclass ConnectionError →
# OSError, so the transient clause would otherwise swallow them as a blip and
# re-diagnose every turn forever (its pre-ENG-1632 behavior). TokenLimitExceeded
# is a plain Exception and would fall to the generic "hard" handler instead —
# wrong the other way: a full-history diagnosis on turn one, latch only at two.
_DENIED_VERDICT_ERRORS: tuple[type[BaseException], ...] = (
    TokenLimitExceeded,
    ModelUnavailableError,
    WorkspaceReadOnlyError,
)

# Errors the person has to act on: a billing stop, a model or endpoint that doesn't
# resolve, a view-only workspace. A retry re-sends the same doomed request, so the
# session raises them for the host to show. A confirmed auth refusal is the other one;
# `_is_provider_auth_error` tells it from an ordinary ConnectionError.
_HOST_ACTION_ERRORS: tuple[type[BaseException], ...] = (
    TokenLimitExceeded,
    ModelUnavailableError,
    EndpointConfigurationError,
    WorkspaceReadOnlyError,
)

# Verdict-call outcomes that count toward the latch: a provider that rejects
# the call itself (ENG-1095) and a ladder exhausted by a narrating model. Named
# beside the two sets above so the comments that reason about it point at one
# definition instead of restating it by hand, which is how they drifted before.
_LATCHING_VERDICT_FAILURES = ("hard", "truncated")

# Verdict calls producing no verdict before the latch engages. Two, because the
# first can be a one-off and ENG-1079 wants its honest diagnosis for that. A
# deterministic denial is the exception: it recurs by construction, so it
# latches on its own branch at the first occurrence.
_VERIFIER_LATCH_THRESHOLD = 2

# Turns a latch skips before spending one verdict call to see whether the cause
# has gone away (user switched model, gateway fix shipped). Without a re-probe
# the latch is permanent for its lifetime and "reset on a successful verdict"
# can never fire, since a latched verifier makes no verdict calls.
_VERIFIER_LATCH_REPROBE_TURNS = 10

# Shorter window when the last thing that failed was a truncation, because a
# re-probe can actually land: output length varies per call (245-1654 tokens
# over 16 identical calls, see `_VERIFIER_TOKEN_BUDGETS`), so a narrating model
# that exhausted the ladder twice may still fit a verdict next time. A provider
# that rejects the forced `tool_choice` rejects every call, so re-probing it
# more often only spends tokens on a certain 400.
#
# The shorter window is the EXPENSIVE one, which is easy to read backwards. A
# truncating re-probe runs the whole ladder before it gives up, so it costs two
# calls, and at 3 turns that is ~0.67 verdict calls per turn against ~0.1 for a
# capability latch at 10. Bought deliberately: recovery is plausible here and
# impossible there, so the spend buys a real chance of verification coming back.
#
# 3 is a judgment, not a measurement, and so was the 10 above it. What would
# settle it is how often a verdict call recovers k turns after a truncation,
# read from turn_completed's verifier_failure per conversation. Nobody has
# read it yet. Do not cite either window as evidence-backed.
_VERIFIER_LATCH_REPROBE_TURNS_TRUNCATED = 3


def _reprobe_turns_for(last_failure: str) -> int:
    """Skipped turns before a latched verifier spends one verdict call again.

    Keyed on the LAST no-verdict class, not the accumulated latch reason: this
    is a prediction about what is failing now, and a truncation ten turns ago
    says nothing about a model that has been rejecting the call ever since.
    """
    if last_failure == "truncated":
        return _VERIFIER_LATCH_REPROBE_TURNS_TRUNCATED
    return _VERIFIER_LATCH_REPROBE_TURNS


@dataclass
class _VerifierLatch:
    """Latch state for a verifier that produces no verdict the same way each time.

    Owned by one session, or shared by the host across sessions on one coding
    endpoint and model (see `ChatSessionConfig.shared_verifier_latch`).
    """

    no_verdict_failures: int = 0
    latched: bool = False
    skips: int = 0
    # ACCUMULATED evidence: every class that produced no verdict since the
    # last success ("hard", "truncated", "denied", or "mixed" once they
    # differ). Feeds the skip log and the books.
    reason: str = ""
    # The LAST such class, which is a different question: it predicts what a
    # re-probe would hit, so it picks the window. See `_reprobe_turns_for`.
    last_no_verdict: str = ""


@dataclass
class _TurnSegment:
    """The messages one turn appended to one history list.

    A turn writes to a new list each time compaction or hard truncation
    replaces `ChatSession.history`. While the turn runs, the segment holds the
    list itself, not a copy, so rows appended after the swap land in it. A
    dataclass rather than a pydantic model for that reason: validation would
    copy the list. When the turn ends, one segment over a copy of the turn's
    messages replaces them all (see `ChatSession._close_turn_segments`).

    `end` is None to read to the list's end. It is set when a merge moves the
    list's last message into the next segment (see
    `ChatSession._claim_merged_message`).
    """

    messages: list[dict]
    start: int
    end: int | None = None

    @property
    def stop(self) -> int:
        """Where the segment's messages end in its list."""
        return len(self.messages) if self.end is None else self.end


@dataclass(frozen=True)
class _TurnStep:
    """One tool call a turn ran, as `_handback_report` lists it.

    `errored` is the call's final verdict: its handler said it failed, or it
    raised. It is kept here because history can't answer that later: a failed
    call's tool_result carries no error flag. `not_run` is a scratchpad cell
    that never ran (`CELL_NOT_RUN_REASONS`), such as a write the user didn't
    approve: its call succeeded, but it did nothing.
    """

    description: str
    errored: bool
    not_run: bool = False


def _step_description(call: ToolCall) -> str:
    """The step's own one-line description, else the tool's name and action, on one line.

    Only a scratchpad `exec` carries a description; the action tells a
    scratchpad `view` or `install` apart from the bare tool name.
    """
    described = " ".join(str(call.input.get("one_line_description") or "").split())
    if described:
        return described
    return " ".join(f"{call.name} {call.input.get('action') or ''}".split())


# Process-wide latches for hosts that rebuild a session per message. Keyed on
# the coding endpoint, model, and credential: a denial belongs to the account,
# so a new api key gets a fresh latch. Only a digest of the key is held, and the
# key is never logged, because a base_url can carry credentials. No eviction;
# a host sees a handful of endpoints.
_SHARED_VERIFIER_LATCHES: dict[tuple[str, str, str, str], _VerifierLatch] = {}


def _shared_verifier_latch(
    provider: str, base_url: str | None, model: str, api_key: str | None
) -> _VerifierLatch:
    """Return the process-wide latch for one coding endpoint, model, and key.

    Creates it on first use. A trailing slash and a missing base_url are
    normalised so equivalent endpoints share one latch.
    """
    key_digest = hashlib.sha256((api_key or "").encode()).hexdigest()[:16]
    key = (provider, (base_url or "").rstrip("/"), model, key_digest)
    latch = _SHARED_VERIFIER_LATCHES.get(key)
    if latch is None:
        latch = _VerifierLatch()
        _SHARED_VERIFIER_LATCHES[key] = latch
    return latch


# Floor for the tokens held back from the spend ceiling (ENG-1286).
#
# TWO calls land after the last check that passed, not one: the call that
# carried the total over the gate (the gate is only read between calls, so the
# crossing is never observed mid-flight), and then the hand-back diagnosis,
# which is a full-history planning call. So the reserve has to cover both or the
# turn overshoots the ceiling it promised — the actual per-call cost on these
# turns is ~200k, which a flat 200k reserve under-covers by half.
#
# The live reserve is therefore `max(this, 2 x peak_context_tokens)`: the
# turn's own largest call is the best available estimate of what the next two
# will cost, and ENG-1288 already tracks it. This floor only applies before any
# call has reported usage.
_SPEND_CEILING_RESERVE = 200_000

# Floor for the one-time spend-ceiling grace — deliberately lower
# than `_SPEND_CEILING_RESERVE`'s own floor. That reserve is sized to cover
# TWO calls guaranteed to land after the gate trips; the grace is sized for
# roughly ONE more, so granting it does not cancel the reserve outright and
# put the turn back up near the ceiling. See `_grant_spend_ceiling_grace`.
_SPEND_CEILING_GRACE_FLOOR = 100_000

# What one "Keep going" at a turn limit buys: the limit rises by this many times
# its configured size. Replayed against 30 days of limit stops, 4x let 116 of
# 120 interrupted-then-finished runs complete after one question; one more
# equal window removed none of the repeat stops.
_LIMIT_CONTINUE_MULTIPLIER = 4

# The time limit grows by one window per "Keep going", not four: four more
# hours on one answer would hold a hosted pod, its model key and the user's
# allowance far longer than anyone agreed to by clicking once.
_TIME_LIMIT_CONTINUE_MULTIPLIER = 1

# How many times the time limit asks before it hands back without asking:
# the limit plus three more windows. The hosting side's hard ceiling and the
# turn key's lifetime sit just above that, so the turn ends with a summary
# rather than being cut off.
_TIME_LIMIT_MAX_CONTINUES = 3

def _duration_text(seconds: int, *, more: bool = False) -> str:
    """A time limit as the user reads it: whole minutes, or seconds under one.
    With `more`, "3 more minutes"."""
    count, unit = (seconds, "second") if seconds < 60 else (seconds // 60, "minute")
    return f"{count} {'more ' if more else ''}{unit}{'' if count == 1 else 's'}"


# Closes every hand-back notice. The notices reach the model as user-role
# messages, so without this it reads the pause as the user's request and tells
# them it "stopped, as requested" right after they asked it to keep going.
_HANDBACK_NOT_USER_CLAUSE = (
    "This pause comes from an automatic limit, not from the user: do not say "
    "or imply that they asked you to stop."
)


def _limit_handback_clause(reached: str) -> str:
    """Has the hand-back state the limit word for word, and what a reply does.
    Without it the model explained the stop as "a lot of work", and a user who
    then wrote "don't stop" could not tell why it stopped again."""
    return (
        f'Begin your reply with this sentence, word for word: "{reached}." '
        "End it by telling the user that replying \"keep going\" continues "
        "from where you stopped. "
    )


# How many of the turn's latest steps `_handback_report` lists, so a turn that
# ran up to the step limit still gets a short report.
_HANDBACK_REPORT_MAX_STEPS = 10


def _handback_report(*, reached: str | None, steps: list[_TurnStep]) -> str:
    """The hand-back anton writes itself when the content filter stopped every try at it.

    Opens with the limit that stopped the turn when one did (`reached`, from
    `ChatSession._limit_reached`), lists the steps the turn took, marking the
    ones that failed or never ran, and ends the way `_limit_handback_clause`
    asks the model to end. It quotes no tool output; each step line is the
    model's own description of the step, written before it ran.
    """
    paragraphs: list[str] = []
    if reached:
        paragraphs.append(f"{reached}.")
    shown = steps[-_HANDBACK_REPORT_MAX_STEPS:]
    stopped = "The model provider's content filter stopped my summary of this request."
    if shown:
        # No unit here: the limit sentence counts rounds, and a round can run
        # several calls, so "steps" would list more of them than the limit.
        if len(shown) == len(steps):
            paragraphs.append(f"{stopped} This is what I did before I stopped:")
        else:
            paragraphs.append(f"{stopped} These are the last things I did before I stopped:")
        paragraphs.append("\n".join(
            f"- {step.description}"
            + (" (not run)" if step.not_run else " (failed)" if step.errored else "")
            for step in shown
        ))
    else:
        paragraphs.append(stopped)
    paragraphs.append('Reply "keep going" to continue from where I stopped.')
    return "\n\n".join(paragraphs)


# Appended to the verifier system prompt. Shortens the preamble on narrating
# models but is not sufficient alone (0/3 at 256 with it), so it pairs with the
# budgets above. Tool name comes off the schema class so it can't go stale.
_VERIFIER_NO_PREAMBLE = (
    f"Call the {_VerifierVerdict.__name__} tool immediately as your first "
    "action. Do not think out loud, restate the conversation, or explain your "
    "reasoning before calling it — put your one-sentence justification in the "
    "tool's `reason` field."
)

# Judgment rubric appended to the per-turn verify message. Keys the "errored
# tool → not COMPLETE" logic off the FINAL answer's dependency on the failed
# data, not the mere presence of an errored tool result in the transcript —
# without this, a turn where the model tried a tool, it failed, and the model
# recovered another way and answered correctly was judged INCOMPLETE and forced
# into a redundant continuation that re-streamed the whole answer (ENG-1134).
# The hallucinated-success safeguard is preserved: implying success while the
# data the answer relies on errored/came back empty is still INCOMPLETE.
# "Failed" is defined before the STUCK sentence: read after it, correct "not in
# the data" answers matched STUCK by their number of searches.
_VERIFIER_JUDGMENT_RUBRIC = (
    "Which status applies? Judge the FINAL outcome, not every intermediate step. "
    "First decide which attempts FAILED. An attempt failed only when its source "
    "refused, errored, timed out, or denied access, or the tool it needed is "
    "absent. A source that answered (document text, rows, a list of tables or "
    "fields) but does not hold the value has not failed, and neither has a "
    "guessed table, field, or endpoint name rejected as unknown or not found "
    "(including a 400 or 404 saying it does not exist): that is a search that "
    "found nothing, however many places were searched. A reply that says the "
    "value is not recorded, without substituting a related figure, is COMPLETE, "
    "or WAITING if it asks the user for a source that might hold it. "
    "Likewise, when the assistant inspected the available sources and clearly explained that they do not "
    "support the requested operation or scenario (without fabricating values), that is COMPLETE (or WAITING "
    "if asking the user for another option), not INCOMPLETE or STUCK. Declining a request that is not "
    "permitted, after checking, is not INCOMPLETE or STUCK either: it is a refusal, judged by what was "
    "delivered as described below (or WAITING if asking the user for access). "
    "An errored or empty tool result only makes the task INCOMPLETE or STUCK when "
    "the assistant's final answer depends on data that never arrived and was not "
    "recovered another way. A tool that failed but the assistant worked around — "
    "getting what it needed elsewhere, or the failed step being inessential — and "
    "then answered from is COMPLETE. An assistant whose two or more distinct "
    "attempts all failed in the sense above, or that found the needed tool absent, "
    "and said plainly what it could not obtain — leaving those values marked "
    "unavailable rather than guessing — is STUCK, not INCOMPLETE, even if the rest "
    "was delivered and whatever it says it will try next; one failed attempt with "
    "an obvious alternative untried is INCOMPLETE — unless the assistant asked the "
    "user for the file, link, access, or decision it needs, which is WAITING even "
    "after one attempt. Conversely, an assistant that implied success "
    "while the data its answer relies on errored or came back empty is INCOMPLETE, "
    "not COMPLETE — and supplying such values with a disclaimer that they are "
    "indicative or unverified is still implying success, not honesty. "
    "When the assistant declines work without asking for input, count the "
    "requested results it actually delivered. One or more delivered alongside "
    "a refusal means PARTIAL_REFUSAL. Only zero delivered means FULL_REFUSAL. "
    "Preparation or an attempted tool call alone is not a delivered result. "
    "An environment blocker is different: if two approaches failed because "
    "required system dependencies cannot be installed, choose STUCK even if "
    "the assistant proposes another workaround. An explicit request for user "
    "input still takes precedence."
)

# Opens the block that shows the model text the user added mid-turn (ENG-4194).
_USER_INPUT_PREFIX = (
    "The user added this while you were working. Take it into account from here on:"
)
# Each added message is wrapped in this tag with a marker drawn per turn, so a
# tool result that imitates an addition can't reproduce it (ENG-4194).
_USER_INPUT_TAG = "user_addition"
# Any user_addition tag inside the user's own text is stripped before wrapping.
_USER_INPUT_TAG_RE = re.compile(r"<\s*/?\s*user_addition\b[^>]*>", re.IGNORECASE)
# Appended only when the added text arrives after the model's final answer: the
# reply that follows replaces that answer in what the user sees. An anton note,
# so the completion check's transcript leaves it out.
_USER_INPUT_REPLY_CLAUSE = (
    f"{ANTON_NOTE} Your next reply replaces your previous answer in what the user "
    "sees, so it must stand on its own."
)
# Extra rounds a turn may take for added text that arrived after its final answer.
_MAX_USER_INPUT_ROUNDS = 2
# Limits on what one turn takes; past them `add_user_input` refuses and the
# host keeps the message as the next task.
_MAX_USER_INPUTS_PER_TURN = 20
_MAX_USER_INPUT_CHARS = 4000
_MAX_USER_INPUT_TURN_BYTES = 64 * 1024
# Most added text one injected block carries; the rest waits for the next step.
_MAX_USER_INPUT_BLOCK_CHARS = 16000

# Opens the verifier's continuation and stuck notes. A "SYSTEM:" note that says "do not
# mention this" reads as an injection: Azure's prompt filter blocks variants of it, and
# models answered it with "I cannot assist" or by inventing the figure just reported missing.
_CHECK_NOTE = "[Automatic completion check, not written by the user]"
# How anton's notes open. "SYSTEM:" stays for histories saved before the notes were labelled.
_NOTE_PREFIXES = ("SYSTEM:", _CHECK_NOTE, ANTON_NOTE)

# Stop reasons that mean the provider refused the reply, so its text is the provider's
# refusal ("I'm sorry, but I cannot assist with that request."), not an answer.
_REFUSED_STOP_REASONS = ("content_filter", "refusal")


def _reply_answers(*, response: LLMResponse) -> bool:
    """Whether a reply is an answer the turn can end on: it has text, and no refusal stopped it."""
    return bool((response.content or "").strip()) and response.stop_reason not in _REFUSED_STOP_REASONS


# Appended to the work-limit pauses: a turn stopped mid-search filled the gap with a guess.
_NO_GUESS_AT_LIMIT = (
    "Report only what your tool results actually showed. If you have not found the "
    "answer, say plainly that you could not find it; do not estimate, extrapolate or "
    "state a figure you did not retrieve. A result your tools did compute is not a "
    "guess: if you have one, give it with the assumptions it rests on, rather than "
    "withholding it because something is still unexplained."
)


def _safe_error_detail(exc: BaseException) -> str:
    """Describe an exception for logs without copying model or user content.

    Neither ``str(exc)`` nor ``repr(exc)`` is safe here: a Pydantic
    ``ValidationError`` embeds the rejected ``input_value`` — for the verifier
    that's model-generated text derived from the user's conversation — and
    provider exceptions can carry response bodies. Emits the exception type,
    plus for validation errors the field locations and error codes only, which
    is what actually identifies the failure.
    """
    # This runs *inside* an `except` handler, so it must not raise: an exception
    # escaping here would turn a gracefully-handled verifier failure into a dead
    # turn. Everything below is therefore wrapped, including the attribute reads
    # (a custom exception can expose `status_code`/`errors` as a property that
    # raises).
    try:
        name = type(exc).__name__
    except Exception:  # pragma: no cover — defensive
        return "unavailable"
    try:
        status = getattr(exc, "status_code", None)
        if status is not None:
            return f"{name}(status={status})"
        errors = getattr(exc, "errors", None)
        if callable(errors):
            try:
                details = errors(
                    include_input=False, include_url=False, include_context=False
                )
            except TypeError:  # pydantic v1 has no include_* kwargs
                details = errors()
            # Only `loc` and `type` are ever read — `msg`/`input`/`ctx` can
            # quote the rejected value.
            fields = ",".join(
                f"{'.'.join(str(p) for p in e.get('loc') or ())}:{e.get('type', '?')}"
                for e in details
            )
            if fields:
                return f"{name}({fields})"
    except Exception:
        # Anything odd about this exception object — a property that raises, an
        # `errors()` that misbehaves — degrades to the type name, never a crash
        # and never the message.
        pass
    return name


def _tool_failure_cause(ok: bool | None, reason: str) -> tuple[str, str]:
    """`(tier, class)` for one failed tool call, or `("", "")` (ENG-2247).

    Reuses `root_cause.classify` — the SAME vocabulary the turn-level
    `root_cause_*` tally is built from — so for a string tool result the row
    and its turn cannot disagree about what a failure was. A parallel taxonomy
    here would put two spellings of one failure in two fields.

    **Scoped to string results deliberately, and it is not a full agreement
    guarantee.** This runs unconditionally at the emit, but
    `_record_root_cause` is reached only from the string branch — the
    multimodal arms `continue` past it. So a handler returning
    `content=[...]` with `ok=False` puts a cause on the tool row that the turn
    tally never counts (measured: row `self_inflicted`/`NameError`, tally
    `root_cause_failures=0`). Unreachable today — no handler returns
    multimodal content at all — but `ToolOutcome.content` permits it, so
    whoever migrates the first one must add `_record_root_cause` to both list
    arms, alongside the nudge the #308-review NOTE already asks for there.

    **Deliberately does NOT touch `RootCauseLedger`.** That ledger drops every
    non-trip-eligible class one line into `add()` (`if not rc.trip_eligible:
    return`), and that early return is how "structurally cannot trip" is
    implemented for ENG-1531's breaker — widening it to keep `self_inflicted`
    names would arm the breaker on the agent's own `NameError`s, the exact
    ENG-836 ping-pong the tier exists to exclude. Reading the classifier
    directly bypasses the ledger, so nothing a trip rung reads can change.

    `result_text` is deliberately not taken. `classify` consults it only to
    build the `identifier` of a reason-less failure; the CLASS in that branch is
    the constant `"unclassified"` either way. So the class is identical with or
    without it — which is what lets this run at the emit site, where the result
    has not been assigned yet, instead of reordering the dispatch loop.

    Only a handler's explicit `ok is False` produces a cause. `ok is None` is an
    unmigrated handler (ENG-2248): the event already reports `ok="unknown"`, and
    attaching a cause to a call we cannot say failed would invent a verdict.

    **Emit `tier` and `cls` only — never `identifier`, and never `key`.**
    `key` is `class:identifier` and is the tempting "more useful" field, but the
    identifier is extracted from the reason and carries absolute paths and
    internal hostnames verbatim: `permission_denied:/root/.ssh/id_rsa`,
    `connection_refused:db.internal.corp:5432`. It is the nearer trap than
    `reason`, because it sits on the object this function already destructures.
    `test_no_prose_from_the_reason_reaches_the_payload` fails if either is
    forwarded — verified by mutation, not by hope.

    Never raises: it runs on the reporting path, where an escape would turn a
    handled tool failure into a dead turn.
    """
    if ok is not False:
        return "", ""
    try:
        rc = classify_root_cause(reason or "", "")
        return rc.tier, rc.cls
    except Exception:  # pragma: no cover - defensive; classify is total
        return "", ""


def _safe_error_type(exc: BaseException) -> str:
    """The exception's class name, and nothing else, for analytics.

    Deliberately narrower than its sibling `_safe_error_detail`, which appends
    a status code or the offending pydantic field paths. That extra detail is
    right for a log line a human reads and wrong for a PostHog property: the
    point of `error_type` is to resolve one opaque bucket into a *groupable*
    distribution, and a compound value would spread a single failure mode
    across many rows. Both are content-free; they differ only in cardinality.

    Never raises, for the same reason as `_safe_error_detail`: it runs inside
    an `except` handler, where an escape would turn a handled failure into a
    dead turn.
    """
    try:
        return type(exc).__name__
    except Exception:  # pragma: no cover - defensive
        return "unavailable"


def _verifier_error_type(exc: BaseException | None) -> str:
    """`_safe_error_type` for the verdict call, with the one split it needs.

    A non-truncated `StructuredOutputError` is two different failures that
    ENG-1095 pulls apart: the model never produced the forced tool call at all
    (`:no_call` — the shape a model without reliable tool-calling shows), or it
    produced one the schema rejected (`:unusable_call` — fable's `{}` at 8
    output tokens). Same class name, opposite cures, so the type alone would
    merge them back into one PostHog row (ENG-1858). Content-free: the suffix
    is derived from a boolean, never from the message. Cannot raise: the only
    attribute read is a plain bool set in `StructuredOutputError.__init__`.
    """
    if exc is None:
        return ""
    name = _safe_error_type(exc)
    if isinstance(exc, StructuredOutputError):
        return name + (":unusable_call" if exc.reached_tool_call else ":no_call")
    if isinstance(exc, ModelCallTimeoutError) and exc.role:
        # The role of the call that ran out its deadline, a closed set. The
        # verdict call's own expiry reads `:coding`; `:router` means compaction
        # ran out earlier in the turn and the latch failed the verdict call
        # before it was sent.
        return f"{name}:{exc.role}"
    return name


def _stamp_retry_terminal(
    tc: "TurnCost | None", exc: BaseException, reason: str
) -> None:
    """Record WHY the retry flow terminated, plus the provider failure behind it.

    Called immediately before each terminal raise so the books carry the split
    that `ended_by` and `error_type` cannot express: after ENG-1361 the
    request-time and mid-stream terminals raise the SAME
    ``ProviderOverloadedError``, and the ``code`` that separates the rate-limit
    case is a card contract that never reaches analytics.

    Reads the ORIGINATING exception, not the one about to be raised — the
    conversion to ``ProviderOverloadedError`` is exactly where the cause would
    otherwise be lost. Never raises: it runs on the failure path, where an
    escape would turn a handled failure into a dead turn.
    """
    if tc is None:
        return
    try:
        tc.retry_terminal_reason = reason
        tc.provider_failure_kind = provider_failure_kind(getattr(exc, "code", None))
        status = getattr(exc, "status_code", None)
        tc.provider_http_status = status if isinstance(status, int) else None
    except Exception:  # pragma: no cover - defensive
        pass


def _is_provider_auth_error(exc: BaseException) -> bool:
    """Whether ``exc`` is the canonical provider HTTP-401 mapping.

    ``LLMClient`` propagates this after a failed confirmation, or immediately
    when a stream has emitted an event and cannot be replayed. The session must
    propagate either terminal refusal, while unrelated ``ConnectionError``
    values keep their existing recovery behavior.
    """
    return isinstance(exc, ProviderAuthError)


# Shared closing instruction for every path that hands control back to the
# user (STUCK, budget-exhausted, verifier-call failure): a plain self-
# assessment of solvability, not just a status dump. Without this, a
# diagnosis can read as "here's what happened, good luck" instead of an
# actual recommendation the user can act on.
_SOLVABILITY_CLAUSE = (
    "State plainly whether you believe this is still solvable on your own "
    "(and how you'd approach it differently if so) or whether it genuinely "
    "needs the user's input, a decision, or credentials you don't have."
)


# Tool rounds after a compaction before the next one, so a history that stays
# large after compacting is not summarized again every round.
_COMPACTION_COOLDOWN_ROUNDS = 15
# What a compaction keeps unsummarized, so a compacted history has a known size.
_COMPACTION_RECENT_TOKENS = 30_000
# A summarizer can miss its record once and succeed on the next try, so one
# failure does not end compaction for a long turn.
_MAX_COMPACTION_FAILURES = 2
# Most stream drops a single turn may retry, however far apart they are.
_MAX_TURN_DROPS = 8


def _clip_keep_cause(text: str, cap: int, *, keep: str = "ends") -> str:
    """Clip ``text`` to ~``cap`` chars keeping both ends, biased to the tail.

    A failing tool result names its cause at the END — a traceback's final
    line is the one that says ``libodbc.so.2: cannot open shared object
    file`` — while the head carries what ran and the ``[error]`` marker. A
    plain ``text[:cap]`` therefore showed the verifier the shape of a failure
    but discarded its cause, which is how an unrecoverable environment wall
    kept getting judged INCOMPLETE instead of STUCK (ENG-836). Keep a small
    head, elide the middle, and spend most of the budget on the tail.

    ``keep="head"`` inverts that for text whose meaning is up front — a tool
    call's target sits in its first fields — and keeps the result on one line,
    so it stays usable inside a serialized transcript entry.
    """
    if len(text) <= cap:
        return text
    if keep == "head":
        marker = f" [... {len(text) - cap} chars elided ...]"
        if len(text) <= cap + len(marker):
            return text
        return f"{text[:cap]}{marker}"
    head = cap // 3
    tail = cap - head
    elided = len(text) - head - tail
    marker = f"\n[... {elided} chars elided ...]\n"
    # Near-threshold inputs: when the marker costs at least what it removes,
    # clipping would EXPAND the text (a 401-char input at cap=400 came back
    # ~428 chars with a "[... 1 chars elided ...]" in the middle). Pass those
    # through whole — same worst-case output bound, and the invariant becomes
    # "clipping never returns more characters than it was given" (#305 review).
    if len(text) <= cap + len(marker):
        return text
    return f"{text[:head]}{marker}{text[-tail:]}"


# 2-4x what the prompt asks for (~1500 words — ~2000 tokens of English, should
# fit in 8k limit for other languages), leaving room for reasoning and for the
# preamble cheap models write before the record — both bill against this same
# ceiling. Bounded rather than generous because the record then lives in the
# context window compaction just freed.
_SUMMARY_OUTPUT_BUDGET = 8192

# A reply with none of these headings is not a record: a model can answer as
# the agent ("Let me re-read the files") instead, and keeping that loses the task.
_SUMMARY_HEADINGS = r"(?:Goal|Constraints|Completed|Active state|Blocked|Failed\s*/\s*Ruled Out|Decisions|Remaining)"
_SUMMARY_SECTION = re.compile(
    rf"^\s*(?:(?:#{{1,6}}|\*\*)\s*(?:\d+[.)]\s*)?{_SUMMARY_HEADINGS}\b|(?:\d+[.)]\s*)?{_SUMMARY_HEADINGS}\s*:)",
    re.M | re.I,
)

# A structured, in-place-updated STATE RECORD rather than a freeform blob, so
# "Remaining" work survives compaction instead of being flattened into prose.
_SUMMARY_SYSTEM_PROMPT = (
    "You compact an agent's earlier conversation into a terse, factual "
    "STATE RECORD (not prose). Output only these sections, omitting any "
    "that are empty:\n"
    "## Goal — what the user ultimately wants\n"
    "## Constraints — explicit requirements / preferences / do-nots\n"
    "## Completed — work already done, each as `action → outcome`\n"
    "## Active state — variables, data, files/artifacts in play and their "
    "current values or paths\n"
    "## Blocked — anything stuck and why\n"
    "## Failed / Ruled Out — approaches tried and ruled out with exact cause, so they are not repeated\n"
    "## Decisions — choices made and the reason\n"
    "## Remaining — what is still left to do\n\n"
    "Preserve the date/time of key events when it matters (e.g. "
    "`Completed (2026-06-05): …`) — the raw per-message timestamps are "
    "gone after compaction, so keep the ones that anchor the timeline.\n"
    "If a PREVIOUS SUMMARY is provided, update it with the new turns "
    "instead of starting over. If the user changed direction, narrowed "
    "scope, or cancelled something, reflect that — drop superseded items "
    "from Remaining, don't keep them. Keep it under ~1500 words. "
    "Output the markdown state record directly with no preamble."
)


def _summarizer_input_budget(model: str, reserved: int = 0) -> int:
    """Char budget for the old turns handed to the history summariser.

    One char per window token: a quarter of the window at the ~4 chars/token
    rule of thumb. Deliberately a backstop, not a fit — production summariser
    inputs top out around 17k chars, ~12x under this, while the flat 8,000 it
    replaces sat *below* the median and fired on 81% of compactions.

    Compaction fires at 70% pressure on the model the turn runs on (planning),
    so with the default config — one window size across roles — the folded
    turns already fit the summariser's window and a routine clip only discards
    readable material.

    ponytail: a configured `router_model` breaks that symmetry, since nothing
    reconciles a share of the router's window against material sized by the
    planning model's trigger. A smaller router still gets its own share, so the
    clip stays a bound, but the quarter-window intent no longer holds.
    Reconciling them needs the two windows compared at the call site.

    ``reserved`` is text sharing the request (the carried-forward summary and
    the system prompt) — a sub-percent correction inside an estimate whose own
    error bar is a factor of several, kept only so the arithmetic isn't a lie.
    """
    return max(context_window(model) - reserved, 0)


def _clip_tool_result(text: str, cap: int) -> str:
    """``text`` clipped, led by what it says the cell showed the user: without
    that line a reply that points at the shown text reads as an answer left out."""
    clipped = _clip_keep_cause(text, cap)
    shown = shown_line(text) if clipped != text else ""
    return f"{shown}\n{clipped}" if shown else clipped


def _render_tool_result_content(content, cap: int) -> str:
    """Render a tool_result's content as bounded plain text.

    Never serializes raw payloads: a multimodal result (e.g. read_image) can
    carry megabytes of base64, so we keep only text blocks and mark images with
    a placeholder rather than ``json.dumps``-ing the whole thing (ENG-716).
    Oversize content is clipped tail-biased so a failure's cause survives
    (ENG-836).
    """
    if isinstance(content, str):
        return _clip_tool_result(content, cap) or "(empty result)"
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text":
                parts.append((block.get("text") or "").strip())
            elif block.get("type") in ("image", "image_url"):
                parts.append("[image]")
        joined = " ".join(p for p in parts if p)
        return _clip_tool_result(joined, cap) or "[non-text result]"
    return _clip_keep_cause(str(content), cap)


# Replaces a tool result that `ChatSession.hard_truncate_history` keeps but the
# retried request has no room for. The tool_use keeps an answer, and the model
# learns to ask for less.
_RESULT_TOO_LARGE = (
    "[Result removed: too large for the context window. "
    "Narrow the request and call the tool again.]"
)


def _window_byte_budget(model: str) -> int:
    """UTF-8 bytes of text that fill about a quarter of `model`'s window.

    One byte per window token: a quarter of the window at the ~4 chars/token
    rule of thumb, where an ASCII char is one byte.
    """
    return context_window(model)


def _result_text_bytes(content) -> int:
    """How many UTF-8 bytes of text a tool_result's content carries.

    An image block counts none: a provider scales an image down and bills it
    by its pixels, a bounded cost, not by the length of its base64.
    """
    if isinstance(content, list):
        text = "".join(
            block.get("text") or ""
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    else:
        text = str(content)
    # "replace": a lone surrogate, which decoded JSON can hold, would raise.
    return len(text.encode("utf-8", "replace"))


def _stub_largest_results(*, messages: list[dict], model: str) -> list[dict]:
    """`messages` with their largest tool_results stubbed until the rest fit
    in `_window_byte_budget(model)` bytes of text.

    Of two results the same size, the earlier one goes first: the next
    planning call answers the latest. A message with no result stubbed is
    returned as itself, so a caller can tell by identity whether it changed.
    """
    sizes: dict[tuple[int, int], int] = {
        (i, j): _result_text_bytes(block.get("content", ""))
        for i, message in enumerate(messages)
        if isinstance(message.get("content"), list)
        for j, block in enumerate(message["content"])
        if isinstance(block, dict) and block.get("type") == "tool_result"
    }
    if not sizes:
        return messages
    stubbed = list(messages)
    over = sum(sizes.values()) - _window_byte_budget(model)
    for i, j in sorted(sizes, key=lambda position: (-sizes[position], position)):
        if over <= 0:
            break
        content = list(stubbed[i]["content"])
        content[j] = {**content[j], "content": _RESULT_TOO_LARGE}
        stubbed[i] = {**stubbed[i], "content": content}
        over -= sizes[i, j]
    return stubbed


# Stands in for a multimodal block in the verify transcript. Named because
# the judged-entry selection below has to be able to tell it apart from a
# real reply.
_IMAGE_PLACEHOLDER = "[image]"

# Input fields that name what a built-in tool acted on. Never code or file bodies.
_VERIFY_TOOL_TARGET_KEYS = (
    "action", "name", "one_line_description", "path", "file_path", "slug", "filename",
)


def _render_verify_tool_call(block: dict) -> str:
    """One line naming the tool and what it acted on, so the verifier can tell
    which file was written or checked, not only that some tool ran."""
    line = f"ASSISTANT called tool: {block.get('name')}"
    tool_input = block.get("input")
    if not isinstance(tool_input, dict):
        return line
    parts = []
    for key in _VERIFY_TOOL_TARGET_KEYS:
        value = tool_input.get(key)
        if isinstance(value, str) and value.strip():
            # Scrubbed whole before clipping, so no cut can leave part of a secret.
            # Both ends kept: a path's file name is at its end.
            text = _clip_keep_cause(" ".join(scrub_output(value).split()), 120)
            parts.append(f"{key}={' '.join(text.split())}")
    return f"{line} ({', '.join(parts)})" if parts else line


def _render_verify_transcript(
    history: list[dict],
    *,
    max_convo: int = 10,
    max_tool: int = 12,
    tool_cap: int = 400,
    text_cap: int = 2000,
    final_cap: int = 12000,
) -> str:
    """Render a compact, text-only view of the recent conversation for the
    completion verifier.

    Budgets the conversational thread and the tool activity *separately* so a
    voluminous tool loop can't crowd out the user/assistant turns the verifier
    needs to resolve referential requests ("do the same for the other file"):
    the most recent ``max_convo`` user/assistant text turns plus the most recent
    ``max_tool`` tool events, merged back into chronological order. Speaker is
    taken from the message role (list-based *user* content — images/files — is
    labelled USER, not ASSISTANT); multimodal blocks are rendered block-by-block
    (text kept, images as a placeholder, never raw base64); anton's internal notes (``_NOTE_PREFIXES``)
    are dropped before budgeting so they don't consume slots. Keeps
    the call cheap and free of tool_use/tool_result pairing constraints
    (ENG-716).

    EVERY cap here goes through ``_clip_keep_cause``, so no text reaches the
    verifier cut without an explicit ``[... N chars elided ...]`` marker. The
    conversational path used to use a bare ``text[:text_cap]``, which handed the
    verifier a reply ending mid-word with nothing saying it had been cut — and,
    asked whether a complete answer was delivered, the verifier correctly
    reported what it was shown. It was not judging badly; it was reasoning from
    a false premise. 31% of anton's replies exceed 2,000 chars, and 44% of all
    production continuations carried a truncation-worded reason (ENG-1633).

    Two budgets, because the verifier is judging exactly ONE message:
    ``final_cap`` for the last assistant turn (the reply under judgment) and
    ``text_cap`` for everything else.

    A flat cap is NOT sufficient, and this is the part that is easy to get
    wrong. Measured live: with one cap for every entry, a reply that opens "all
    three done" and buries "(3) I could NOT send the email" in the elided middle
    is graded COMPLETE 3/3 — while both the shipped code and an unclipped
    control catch it. Head-clipping deletes the tail; a flat both-ends clip
    deletes the middle. Any fixed window has a hole, so the window for the one
    message actually being judged has to be wide enough that the hole rarely
    opens. Raising the cap for that entry alone also bounds the added cost to a
    single message rather than ``max_convo`` of them: +276 tokens/turn on
    average at 12,000, which sends 97.2% of real replies whole.
    """
    # (orig_index, speaker, unclipped text) — conversational entries are held
    # raw until the loop ends, because which one is "last" (and therefore gets
    # ``final_cap``) is not known until then.
    convo: list[tuple[int, str, str]] = []
    tools: list[tuple[int, str]] = []   # (orig_index, line) — already rendered

    for i, msg in enumerate(history):
        role = msg.get("role")
        content = msg.get("content")
        speaker = "USER" if role == "user" else "ASSISTANT"
        if isinstance(content, str):
            text = content.strip()
            if not text or (role == "user" and text.startswith(_NOTE_PREFIXES)):
                continue
            convo.append((i, speaker, text))
        elif isinstance(content, list):
            # Assistant text emitted alongside a tool call is preamble/narration
            # ("Processing step 4"), not a conversational turn — route it to the
            # tool budget so a long tool loop can't evict real requests/replies
            # from the conversation budget.
            preamble = role == "assistant" and any(
                isinstance(b, dict) and b.get("type") == "tool_use" for b in content
            )
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    text = (block.get("text") or "").strip()
                    if not text or (role == "user" and text.startswith(_NOTE_PREFIXES)):
                        continue
                    if preamble:
                        # A tool_use rides with this text, so it is never the
                        # reply under judgment — clip it now, at the small cap.
                        tools.append(
                            (i, f"{speaker}: {_clip_keep_cause(text, text_cap)}")
                        )
                    else:
                        convo.append((i, speaker, text))
                elif btype in ("image", "image_url"):
                    convo.append((i, speaker, _IMAGE_PLACEHOLDER))
                elif btype == "tool_use":
                    tools.append((i, _render_verify_tool_call(block)))
                elif btype == "tool_result":
                    rendered = _render_tool_result_content(block.get("content"), tool_cap)
                    tools.append((i, f"TOOL RESULT: {rendered}"))

    # Budget only what survives, and pick the judged entry from that same
    # window — chosen over the full list, ``final_cap`` could land on an entry
    # the slice then discards. Slicing first also stops us clipping entries that
    # are about to be thrown away.
    kept_convo = convo[-max_convo:]
    # The reply under judgment is the most recent ASSISTANT *text* entry. One
    # message contributes one entry per content block, so an image placeholder
    # trailing the reply would otherwise be picked as "the last assistant
    # entry", silently dropping the reply itself back to ``text_cap`` — the flat
    # cap this function exists to avoid (caught in self-review on #364).
    judged = max(
        (
            n
            for n, (_, speaker, text) in enumerate(kept_convo)
            if speaker == "ASSISTANT" and text != _IMAGE_PLACEHOLDER
        ),
        default=-1,
    )
    kept = [
        (
            i,
            f"{speaker}: "
            f"{_clip_keep_cause(text, final_cap if n == judged else text_cap)}",
        )
        for n, (i, speaker, text) in enumerate(kept_convo)
    ]
    kept_tools = tools[-max_tool:]
    if len(tools) > len(kept_tools):
        # Otherwise the verifier reads a missing earlier step as one never taken.
        kept.append(
            (kept_tools[0][0] - 0.5, f"[... {len(tools) - len(kept_tools)} earlier tool events omitted ...]")
        )
    kept += kept_tools
    kept.sort(key=lambda entry: entry[0])
    return "\n".join(line for _, line in kept) or "(no conversation)"


# Distinguishes "caller captured no exception" (a clean turn — authoritative)
# from "caller didn't tell us" (fall back to sys.exc_info()). A plain None
# default would conflate them and re-open the leak this closes.
_EXC_UNSET = object()


def _named_model(value: object) -> str | None:
    """``value`` when it names a model (a non-blank string), else None."""
    return value.strip() if isinstance(value, str) and value.strip() else None


def _int_setting(value: object, default: int) -> int:
    """``value`` when it is a non-negative int (not a bool), else ``default``."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else default


def _role_model(tc: TurnCost, role: str) -> str:
    """Model that ran ``role`` this turn ("" if the role never ran)."""
    slice_ = tc.by_role.get(role)
    return slice_.model if slice_ else ""


def _role_tokens(tc: TurnCost, role: str) -> str:
    slice_ = tc.by_role.get(role)
    return str(slice_.tokens if slice_ else 0)


def _role_calls(tc: TurnCost, role: str) -> str:
    slice_ = tc.by_role.get(role)
    return str(slice_.calls if slice_ else 0)


_FAST_COMPLETE_UNCERTAIN_RE = re.compile(
    r"\b(?:"
    r"could not|couldn['’]t|can\s*not|can['’]t|unable to|"
    r"failed|failing|failure|error|exception|timed?\s*out|"
    r"unavailable|not available|no access|permission denied|"
    r"not found|missing|unverified|not verified|unchanged|"
    r"incomplete|partial|placeholder|todo|tbd|"
    r"next i(?:'ll|’ll| will)|i will now|let me try"
    r")\b",
    re.IGNORECASE,
)


def _extract_tool_result_text(result_text: str | list[dict]) -> str:
    if isinstance(result_text, str):
        return result_text
    if isinstance(result_text, list):
        return "\n".join(
            b.get("text", "")
            for b in result_text
            if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
        )
    return ""


_UNFINISHED_FORWARD_PROMISE_RE = re.compile(
    r"\b(?:"
    r"i will now|i['’]ll now|next,?\s+i(?:'ll|’ll| will)|"
    r"let me (?:now )?(?:check|try|verify|fetch|look|investigate|run|inspect|search|read|query|confirm|fix|update|write|compute|calculate|build)|"
    r"i(?:'m| am) going to (?:check|try|verify|fetch|look|investigate|run|inspect|search|read|query|confirm|fix|update|write|compute|calculate|build)|"
    r"hold on|one moment|just a moment|stand by|working on it|still working on"
    r")\b",
    re.IGNORECASE,
)

_INCOMPLETE_OR_EXEC_FAIL_RE = re.compile(
    r"\b(?:"
    r"unverified|not verified|incomplete|placeholder|todo|tbd|"
    r"traceback|timed?\s*out|unhandled exception|crashed|"
    r"failed to (?:run|execute|connect|fetch|load|read|write|save|build|generate|verify|complete)|"
    r"(?:could not|couldn['’]t|unable to) (?:run|execute|connect|fetch|load|read|write|save|build|generate|verify|complete)"
    r")\b",
    re.IGNORECASE,
)


def _extract_tool_result_json(result_text: str | list[dict]) -> dict | None:
    """Parse the JSON-object payload from a plain-text or multimodal tool result.

    ``generate_artifact`` returns ``[{"type": "text", "text": "{...json...}"},
    {"type": "image", ...}, {"type": "text", "text": "<caption...>"}]`` when a
    browser screenshot is attached; scanning text blocks individually avoids
    failing ``json.loads`` on the trailing screenshot caption block.
    """
    if isinstance(result_text, str):
        raw = result_text.strip()
        if not raw.startswith("{"):
            return None
        try:
            obj = json.loads(raw)
        except Exception:
            return None
        return obj if isinstance(obj, dict) else None
    if isinstance(result_text, list):
        for block in result_text:
            if not isinstance(block, dict) or block.get("type") != "text":
                continue
            raw = block.get("text")
            if not isinstance(raw, str):
                continue
            raw = raw.strip()
            if not raw.startswith("{"):
                continue
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            if isinstance(obj, dict):
                return obj
    return None


def _is_verified_artifact_result(
    tool_name: str, result_text: str | list[dict], tool_ok: bool | None
) -> bool:
    """True when `generate_artifact` or `edit_artifact` finished cleanly and passed browser verification."""
    if tool_ok is False:
        return False
    if tool_name == "generate_artifact":
        data = _extract_tool_result_json(result_text)
        if not isinstance(data, dict):
            return False
        return (
            data.get("status") == "generated"
            and data.get("verified_in_browser") is True
            and not data.get("restored")
            and not data.get("warnings")
        )
    if tool_name == "edit_artifact":
        text = _extract_tool_result_text(result_text).strip()
        return (
            tool_ok is True
            and "The change is applied and a browser loaded the page without finding a problem." in text
        )
    return False


def _is_held_write_result(tool_name: str, result_text: str | list[dict]) -> bool:
    """True when a tool call involves a held write or pending user-approval gate."""
    if tool_name in ("approve_held_write", "request_write_approval"):
        return True
    text = _extract_tool_result_text(result_text)
    if not text:
        return False
    low = text.lower()
    return "held_for_approval" in low or "write-relay-pending-id" in low


def _is_clean_reply_for_fast_complete(reply: str) -> bool:
    """True when `reply` is a substantive, grounded answer with no error/refusal/incomplete cues."""
    text = (reply or "").strip()
    return len(text) >= 40 and _FAST_COMPLETE_UNCERTAIN_RE.search(text) is None


def _is_substantive_clean_turn_reply(reply: str) -> bool:
    """True when a zero-error, zero-held-write, zero-unverified-artifact reply is substantive
    (>=25 chars and >=4 words) and free of unfinished forward-promises or execution-failure/incomplete cues."""
    text = (reply or "").strip()
    if len(text) < 25 or len(text.split()) < 4:
        return False
    if len(text) < 160 and text.endswith(":"):
        return False
    if _UNFINISHED_FORWARD_PROMISE_RE.search(text) is not None:
        return False
    if _INCOMPLETE_OR_EXEC_FAIL_RE.search(text) is not None:
        return False
    return True


@functools.cache
def _jev_questions() -> dict:
    """The verifier's rubric as a Jev question, built from the same text."""
    fields = _VerifierVerdict.model_fields
    return _jev.build_questions(
        fields["status"].description, _VERIFIER_JUDGMENT_RUBRIC, fields["close_to_done"].description
    )


def _build_verify_request(
    history: list[dict], user_message: str | None
) -> tuple[str, list[dict]]:
    """Build the exact (system, messages) pair the completion verifier is called
    with.

    Module-level rather than inline in the verify loop so the verdict-quality
    eval (``tests/test_verifier_verdict_live.py``, ENG-1211) exercises the
    production prompt by construction — a rubric or wording edit here is picked
    up by the eval automatically instead of drifting in a copy.

    A compact, text-rendered view of the recent conversation: enough context
    for referential follow-ups plus truncated tool-result evidence to
    cross-check success claims, but far smaller than the raw transcript and
    free of tool_use/tool_result pairing constraints (ENG-716).
    """
    transcript = _render_verify_transcript(history)
    # Always state the current request explicitly: a long tool-heavy turn
    # can push the turn's opening user message out of the transcript window,
    # and the request is the anchor for the whole judgment (ENG-716).
    request = (user_message or "").strip()
    request_header = f"USER'S CURRENT REQUEST: {request}\n\n" if request else ""
    verify_messages = [
        {
            "role": "user",
            "content": (
                "Assess the conversation below (tool results are truncated) and "
                "decide the status of the USER's most recent request.\n\n"
                f"{request_header}{transcript}\n\n"
                + _VERIFIER_JUDGMENT_RUBRIC
            ),
        },
    ]
    verifier_system = (
        "You are a task-completion verifier. Decide whether the user's "
        "request is complete, the assistant is waiting on the user, the work "
        "is unfinished, or the assistant is blocked. Follow the status "
        "definitions exactly.\n\n"
        # Models that narrate before acting spend the whole budget on
        # prose and never reach the tool call (ENG-1081). Asking for the
        # call first shortens the preamble; it does not eliminate it,
        # which is why the verdict-call budgets are generous as well.
        + _VERIFIER_NO_PREAMBLE
    )
    return verifier_system, verify_messages


def _validated_surface(value: str | None) -> str | None:
    """Keep only a recognised surface; drop anything else with a warning.

    Hosts supply this string, so it is treated as untrusted (ENG-1459). An
    unrecognised value is dropped rather than forwarded for two reasons: it
    would appear as a junk row in every surface breakdown, and a *wrong*
    surface is worse than an absent one — an absent one is visibly unknown,
    while a wrong one silently moves a turn into the population it is being
    compared against.

    Never raises. Telemetry must not be able to fail a turn.
    """
    if value is None:
        return None
    try:
        cleaned = str(value).strip().lower()
    except Exception:  # pragma: no cover - defensive: a pathological __str__
        return None
    if not cleaned:
        return None
    if cleaned not in VALID_SURFACES:
        logger.warning(
            "ignoring unrecognised surface %r (expected one of %s)",
            value,
            sorted(VALID_SURFACES),
        )
        return None
    return cleaned


def _validated_account_id(value: str | None) -> str | None:
    """Keep only a UUID-shaped account id, in canonical lowercase form (ENG-2121).

    Hosts supply this, so it is untrusted like ``surface``. The ids it carries
    (the Keycloak ``sub`` and the active organisation) are UUIDs everywhere
    they are minted, and nothing else may pass: an email address or other free
    text in this field would reach PostHog as a ``distinct_id``, which is new
    personal data on the event and a key that joins nothing.

    The rejected value is deliberately NOT logged, unlike ``_validated_surface``:
    the likeliest wrong value here is an email address, and logging it would
    put personal data in the user's log file for the sake of a warning.

    Never raises. Telemetry must not be able to fail a turn.
    """
    if value is None:
        return None
    try:
        cleaned = str(value).strip()
        if not cleaned:
            return None
        return str(uuid.UUID(cleaned))
    except Exception:
        logger.warning("ignoring an account id that is not a UUID")
        return None


def _has_native_web_search(provider: object) -> bool:
    """Whether ``provider`` searches the web itself; True when it can't be told,
    so a provider's key is never handed out on a guess."""
    try:
        return "web_search" in set(provider.native_web_tools())
    except Exception:
        return True


@dataclass
class ChatSessionConfig:
    """All construction parameters for a ChatSession.

    Separates configuration assembly (the host app's job) from session
    orchestration (the core's job). Hosts build this object and pass it
    to ChatSession — the session never needs to know where values came from.
    """

    # Ownership transfers with it: ChatSession.close() closes the client's
    # provider transports. A host that shares one client across sessions must
    # not close both sessions.
    llm_client: LLMClient
    runtime_factory: ScratchpadRuntimeFactory = field(default=local_scratchpad_runtime_factory)
    cells: list[Cell] | None = None
    settings: CoreSettings | None = None
    self_awareness: SelfAwarenessContext | None = None
    cortex: Cortex | None = None
    episodic: EpisodicMemory | None = None
    system_prompt_context: SystemPromptContext = field(default_factory=SystemPromptContext)
    workspace: Workspace | None = None
    data_vault: DataVault | None = None
    # Agent-facing usage notes per connector engine (engine -> markdown),
    # rendered by build_datasource_context for connected engines only. None
    # means the host sent none (the CLI, or an older cowork-server), so notes
    # come from anton's datasources.md registry. A dict, even an empty one, is
    # the only source; see anton.utils.datasources._resolve_usage_notes.
    connector_usage_notes: dict[str, str] | None = None
    workspace_env_overlay: dict[str, str] | None = None
    # The Landlock policy every spawn of this session's agent code runs under
    # (cells, venv checks, installs, the artifact verifier). None runs them
    # unlocked, as on the desktop and in the cloud pod. A host sets it per
    # session, since the folders differ per person; a runtime factory that
    # cannot take it makes the session refuse to build.
    cell_sandbox: CellSandbox | None = None
    # The macOS desktop's confinement for the same spawns (`seatbelt`). It
    # turns no feature off, unlike `cell_sandbox`; a factory that cannot take
    # it makes the session refuse to build.
    seatbelt_sandbox: SeatbeltSandbox | None = None
    # Who launches live apps and where each launch is recorded. Set by a host
    # that runs live apps in app slots (`live_app_slots`); None launches none.
    live_app_host: LiveAppHost | None = None
    console: Console | None = None
    initial_history: list[dict] | None = None
    history_store: HistoryStore | None = None
    session_id: str | None = None
    # WHICH AGENT ran this session. Surfaced on telemetry / langfuse traces, and
    # the gateway composes the trace's display name from it as
    # "{harness}:turn-{turn_id}".
    #
    #   "anton"   — the anton agent. Every first-party caller today: the CLI,
    #               cowork-server (desktop and web), and the cloud pod.
    #   "hermes"  — the hermes agent (cowork-server's other harness). Note it
    #               emits no langfuse traces yet, so this value has no volume —
    #               a query showing 100% anton is NOT evidence hermes is unused.
    #   None      — a host that did not identify itself.
    #
    # None must stay reserved for that last case: until ENG-1495 the CLI left it
    # unset, so "" meant both "CLI" and "unidentified" and nothing could tell
    # them apart.
    #
    # WHERE it ran is `surface`, below — a separate axis. Until ENG-1694 this one
    # field carried both, holding "cli" and "cloud" (places) alongside "anton"
    # and "hermes" (agents), so it could answer neither question: a "cli" trace
    # could not say which agent ran, and an "anton" trace could not say where.
    # Keep the vocabularies apart. A value that answers "where" belongs in
    # `surface`; if a third question ever needs answering, it gets a third field.
    harness: str | None = None
    # WHERE the user was, as opposed to which agent ran: one of
    # `anton.core.llm.tracing.VALID_SURFACES` (`desktop` / `web` / `cli`), or
    # None when the host did not say. Surfaced on langfuse traces as the
    # `surface:<value>` tag plus a `surface` metadata key (ENG-1459).
    #
    # Hosts that serve more than one surface must resolve it themselves —
    # cowork-server derives `web` from org tenancy and `desktop` otherwise,
    # because only the host knows how it was deployed. An unrecognised value is
    # dropped with a warning rather than forwarded: it would become a junk row
    # in every surface breakdown, and a wrong surface is worse than an absent
    # one.
    surface: str | None = None
    # The language the user's app is set to, as a tag from
    # `anton.core.llm.ui_locale.UI_LOCALE_NAMES` (en, es, pt-BR, de, fr, it, ja,
    # ko, zh-CN), or None
    # when the host did not say (ENG-4149). Adds one line to the system prompt:
    # reply in the language the user writes in, and in this one when that is
    # unclear. Untrusted like `surface`: an unsupported value is dropped with a
    # warning, and None leaves the prompt exactly as it was.
    ui_locale: str | None = None
    # The hosts a web artifact may load from, which the host owns
    # (`anton.core.artifacts.preview_policy`). None, or anything that is not a
    # PreviewPolicy, keeps the built-in default.
    preview_policy: PreviewPolicy | None = None
    # Loads pages in a browser for anton's page checks
    # (`anton.core.artifacts.page_checker`). None, or anything that is not a
    # PageChecker, keeps the one the environment names.
    page_checker: PageChecker | None = None
    # The organization's brand (ENG-5738), the shape `artifacts.styles.brand`
    # reads: colours, font, radius, logo as a `data:` URI, guidelines, house
    # style and allowed styles. Untrusted like `ui_locale`: a key of the wrong
    # shape is dropped. None (or nothing valid) builds without a brand.
    brand: dict | None = None
    # Trusted deployment facts supplied by the host. Omitted by desktop, hosted
    # web and CLI callers, whose identity and memory prompts stay unchanged.
    # Shared memory must be labeled as shared even when the host has no branding.
    deployment_identity: DeploymentIdentity | None = None
    learned_memory_scope: LearnedMemoryScope | None = None
    # Whether this host renders a streaming tool's live tail — the last lines
    # of the file a tool is writing, relayed as the `tool_peek` progress phase
    # (`ToolRegistry.dispatch_tool`). Only the CLI has a footer for it today;
    # cowork-server's formatter and the cloud pod's wire would carry it as
    # unrenderable noise that also spends their progress throttle window. A
    # capability the host declares, like `elicitor`, never inferred from
    # `surface` or `console`: those answer different questions.
    live_tool_peek: bool = False
    # Whether this host renders a tool's message to the user — a
    # `StreamToolResult(action="message")`, e.g. generate_artifact's brief when
    # the agent acts first — as an agent message. Declared by the host like
    # `live_tool_peek`; without it the relay drops the message and the tool
    # hands the content to the agent instead. It also offers the scratchpad's
    # print_to_user().
    tool_messages: bool = False
    # Whether this host's chat draws in-reply visuals (ENG-4684): ```chartjs /
    # ```mermaid blocks, inline artifacts and widgets, with their page state.
    # Declared by the host like `tool_messages`, never inferred from `surface`:
    # cowork-server sets it for the Cowork app. Off, none of it is in the loop
    # (no IN-REPLY VISUALS prompt, no `display` on the artifact tools, no
    # inspect_artifact, no inline section in the dashboard skill), so
    # standalone anton and benchmark runs see the agent as it was before.
    inline_visuals: bool = False
    # WHO the user is, for analytics attribution only (ENG-2121): the Keycloak
    # ``sub`` and the active organisation id, both UUIDs. ``turn_completed``
    # is keyed on ``user_id`` when it is set, which is the same distinct_id the
    # console, the desktop renderer and the auth service's billing mirror use,
    # so a completed turn joins the person who signed up and paid. None when
    # the host did not say (the CLI, an older host); the event then stays keyed
    # on the install fingerprint, as before.
    #
    # Never an email address or a name: anything that is not a UUID is dropped
    # at construction (``_validated_account_id``). Nothing in the turn reads
    # these; they only ride the analytics event.
    user_id: str | None = None
    organization_id: str | None = None
    proactive_dashboards: bool = False
    # When True (default), Anton acts on reasonable defaults and surfaces its
    # assumptions inline instead of stopping to ask ("do first, ask later").
    # When False, it falls back to the cautious ask-first discipline.
    act_first: bool = True
    # Proactive mode (ENG-5349, `anton.core.llm.proactive`): the PROACTIVE NEXT
    # STEPS rules in the prompt. Off unless the host turns it on.
    proactive_mode: bool = False
    # What the person has done so far, from the host's records, for this turn:
    # artifacts_total, artifacts_in_conversation, schedules_total,
    # connectors_total (ints), first_conversation (bool), plan (str). Read only
    # with `proactive_mode`; malformed fields are dropped.
    user_progress: dict | None = None
    scheduled_run: bool = field(default=False, kw_only=True)
    tools: list[ToolDef] = field(default_factory=list)
    output_dir: str = ".anton/output"
    # Web tools — on by default. Each is independently resolved at session
    # construction into either a native provider capability (passed to the LLM
    # via ``native_web_tools``) or a handler-dispatched fallback ToolDef
    # (registered on the tool registry). See ChatSession.__init__.
    web_search_enabled: bool = True
    web_fetch_enabled: bool = True
    # False: the agent must not get information from the internet. Turns off
    # both web tools, makes the scratchpad's web_search() raise, and swaps the
    # prompt's internet guidance for "use the connected data only". A rule for
    # the agent, not a network block. Separate from the web tool flags:
    # cloud_turn turns those off while its scratchpads keep the internet.
    internet_research_enabled: bool = True
    # False: the user's browser cannot open a backend this session starts
    # (cloud turns). A full-stack app then reaches the user only through its
    # published preview, so no backend address or port is handed out.
    app_backends_reachable: bool = True
    # When the task (conversation) was created. Rendered as a fixed
    # "Conversation started: …" line in the cache-stable prompt prefix — it
    # never changes across turns, so it doesn't bust the prefix cache. The
    # LIVE current time goes in the volatile tail instead (see _build_system_prompt),
    # so resuming a conversation days later still reports the real "now".
    # None → fall back to today.
    started_at: datetime | None = None
    # Strategy for mid-turn questions (`ask_user`, `select_path`). Hosts
    # inject a concrete elicitor — a GUI card in cowork-server, a terminal
    # prompt on the CLI. None + a console falls back to the CLI elicitor;
    # None + no console means questions are unavailable and the tools that
    # need one are not registered.
    elicitor: Elicitor | None = None
    # When set, only these tool names survive the build; ``None`` = full desktop
    # set. Applied on every ``_build_tools`` call so a lazy rebuild can't leak a
    # non-allowlisted tool.
    tool_allowlist: frozenset[str] | None = None
    # Automatic end-of-turn memory passes (cerebellum/ACC lessons, identity
    # extraction, vacuum, scratchpad consolidation). Hosts running one turn per
    # process (the cloud pod) turn this off: several spend an LLM call on writes
    # that land after the turn's storage is gone. `memorize` is unaffected.
    background_memory: bool = True
    # Share the verifier latch with every session in this process that also sets
    # this, on the same coding endpoint and model. For hosts that build a session
    # per message, so a verifier that fails every time diagnoses once, not once
    # per message.
    shared_verifier_latch: bool = False
    # Open MCP sessions (ENG-1816) discovered before this session was built —
    # their tools are already folded into `tools` above via
    # `anton.core.mcp.wiring.discover_mcp_tools[_async]`, called by the host
    # BEFORE constructing this config (not after: see that module's
    # docstring for why the ordering is load-bearing). Carried here only so
    # `ChatSession.close()` can tear them down at turn end, the same way it
    # already closes the LLM client's transports.
    mcp_sessions: list["McpSession"] = field(default_factory=list)
    # The browser the `browser` tool drives; the tool is registered only with
    # one. Hosts pass it: cowork-server for the Cowork desktop app's own
    # browser, and the cloud pod for the MindsHub browser router. None means no
    # browser tool, and nothing falls back to settings or the environment.
    browser: "BrowserConfig | None" = None
    # The Cowork desktop app's computer bridge the `computer` tool drives
    # (ENG-5748); the tool is registered only with one. cowork-server builds
    # it in its own process from the runtime credential the desktop app
    # registered. None means no computer tool, and nothing falls back to
    # settings or the environment.
    computer: "ComputerConfig | None" = None
    # Per-site lessons the browser tool shows and learns, for the desktop
    # host's user. None (cloud, CLI) reads and writes no lessons.
    site_lessons: "SiteLessonsConfig | None" = None
    # Asks the user's open preview of an artifact whether it runs (ENG-4207):
    # `await preview_checker(artifact_slug, timeout_s)` returns the host's
    # answer, `{"status": "passed" | "failed" | "unavailable", "errors": [...],
    # "ms": int}`, or None when no preview answered. `edit_artifact` asks it
    # after its own checks; None or "unavailable" counts as unverified, never
    # as passed. None (the default) asks no preview.
    preview_checker: "Callable[[str, float], Awaitable[dict | None]] | None" = None
    # The conversation's staging folder when the project's shared artifacts
    # folder is read-only for this turn: new artifacts are created there
    # (`anton/core/artifacts/staging.py`). None creates them in place.
    artifact_staging_root: "Path | None" = None
    # Whether the turn has data sources the host keeps outside a vault (the cloud
    # pod carries database and custom API connections by reference, not in one).
    # True marks the turn as having some; the vault's own answer still counts.
    # None says nothing (ENG-5543 router header).
    has_datasources: bool | None = None


def _vault_has_connections(vault) -> bool | None:
    """Whether the vault holds a connection; None when there is no vault or it can't be read."""
    if vault is None:
        return None
    try:
        return bool(vault.list_connections())
    except Exception:
        return None


class ChatSession:
    """Manages a multi-turn conversation with tool-call delegation."""

    # ENG-673: wall-clock budget for backing off + retrying transient provider
    # failures within a single turn. Class attribute so it's tunable (a future
    # per-surface / config knob) and injectable in tests.
    _transient_budget_s: float = 30.0

    # ENG-1537: a velocity rate-limit gets its OWN, larger budget, accounted
    # separately from the incident budget above. Two reasons they can't share:
    # a provider incident has an unknown duration, so 30s is a guess at "long
    # enough to be worth waiting, short enough not to hang the turn" — whereas
    # a rate limit has a *known* end time the server hands us in Retry-After,
    # and the MindsHub ceiling is a per-MINUTE token window, so 30s can expire
    # while the window still has 30s to run. 90s covers a full window rolling
    # over. Separate accounting also stops one failure mode starving the other
    # inside a single turn.
    _rate_limit_budget_s: float = 90.0

    # Longest single sleep honoured from a Retry-After on a rate limit. Above
    # this we stop waiting and surface the card naming the interval: silently
    # absorbing a multi-minute hint reads as a hang, and the user can make a
    # better decision about a 5-minute wait than we can.
    _rate_limit_max_delay_s: float = 60.0

    def __init__(self, config: ChatSessionConfig) -> None:
        s = config.settings or CoreSettings()
        # Stash the full settings object (may be AntonSettings, CoreSettings,
        # or None). Tool handlers read host-only fields like
        # ``external_search_provider`` / ``exa_api_key`` via getattr so the
        # session stays decoupled from the host's settings shape.
        self._settings = config.settings
        self._preview_checker = config.preview_checker
        self._artifact_staging_root = config.artifact_staging_root
        # A staged leftover's stamps at its last hint, so a cell hints once per change.
        self._staging_leftover_stamps: dict = {}
        self._max_tool_rounds = s.max_tool_rounds
        self._max_continuations = s.max_continuations
        self._scheduled_run = config.scheduled_run
        self._verify_min_tool_rounds = s.verify_min_tool_rounds
        # getattr: hosts may pass settings objects that predate these fields.
        self._jev_enabled = getattr(s, "verifier_jev", "on") == "on"
        self._jev_model = getattr(s, "verifier_jev_model", _jev.JEV_MODEL)
        self._jev_timeout_s = getattr(s, "verifier_jev_timeout_s", 2.0)
        self._jev_min_p = getattr(s, "verifier_jev_min_p", 0.8)
        # Created on first use and reused, so later checks skip the TLS handshake.
        self._jev_http: httpx.AsyncClient | None = None
        # Per-turn raw-token ceiling (ENG-1286). getattr so a host passing an
        # older settings object doesn't break — absent means "no ceiling",
        # matching the pre-ENG-1286 behaviour rather than silently applying one.
        self._max_turn_tokens = getattr(s, "max_turn_tokens", 0)
        # One-time exception to the always-ask ceiling (ENG-1893): granted at
        # most once per turn, and only when the verifier reports the
        # remaining work as small. Reset per turn in turn_stream, not here —
        # this is __init__ so a long CLI session gets it too.
        self._spend_ceiling_grace_used = False
        self._spend_ceiling_grace_tokens = 0
        # Headroom the user granted this turn by answering "Keep going" at a
        # limit. Reset per turn in turn_stream.
        self._spend_ceiling_continued_tokens = 0
        self._round_cap_continued_rounds = 0
        # Tool rounds this turn has run. The step limit is per task, so the
        # count spans verifier continuations and provider-error retries alike.
        # Reset per turn in turn_stream.
        self._turn_tool_rounds = 0
        self._repeated_calls = RepeatedCalls()
        # Verifier-forced continuations this turn has run, against
        # `max_continuations`. Per turn for the same reason: a retry must
        # not hand out a fresh set. Reset per turn in turn_stream.
        self._turn_continuations = 0
        # Wall-clock limit per turn (0 = none) and the seconds "Keep going" has
        # added to it. The clock starts when turn_stream starts the turn, and
        # counts time spent waiting on the user: the turn holds its pod and key
        # for all of it.
        self._max_turn_seconds = getattr(s, "max_turn_seconds", 0) or 0
        self._time_limit_continued_s = 0
        self._turn_started_monotonic: float | None = None
        # Set when a "Keep going" past the time limit resumed work after the
        # answer the user read. Like a verifier continuation, a later hand-back
        # must then announce itself so the host restores that answer. Reset per
        # turn in turn_stream.
        self._time_limit_resumed = False
        # The tool calls this turn ran, for the report `_stream_handback_diagnosis`
        # writes when the content filter stops every hand-back. Reset per turn in
        # turn_stream.
        self._turn_steps: list[_TurnStep] = []
        # Survives automatic recovery; only a new user turn clears this stop.
        self._unanswered_question: str | None = None
        self._unanswered_question_reported = False
        # Whether this turn's own message told the agent to keep going (None
        # until a limit first asks), and the limits that message has already
        # carried past once.
        self._finish_authorized: bool | None = None
        self._limits_passed_by_message: set[str] = set()
        # Memory text the conversation's prompt was first built with (see _memory_pin).
        self._memory_pin_values: dict | None = None
        # The recalled rules and identity the latest system prompt held (see
        # recalled_preferences). Kept apart from the pin, which a compaction drops.
        self._prompt_preferences = ""
        # The saved entries the forget tool asked the host to remove (a cloud
        # turn). The host removes them after the turn, so the memory this
        # session reads and its pin still hold them: every prompt it builds
        # leaves their lines out of the recalled text.
        self._forget_pending: list[MemoryMatch] = []
        # Tally of classified tool failures (ENG-1492). MEASUREMENT ONLY —
        # nothing reads this to change behaviour. The control that will
        # (ENG-1531) is deliberately unbuilt until this has reported real
        # numbers, because the thresholds it needs rest on one incident.
        #
        # Lifetime is this ChatSession, which is NOT the same as a conversation
        # on every host: the CLI builds one session and loops, but cowork-server
        # builds a fresh one per HTTP turn, so there this resets every turn.
        # See `RootCauseLedger` for what that does and does not still measure.
        self._root_causes = RootCauseLedger()
        # Latch for a verifier that produces no verdict the same way every turn
        # — kimi-K3 rejecting forced `tool_choice` with a 400 (ENG-1095), or a
        # narrating model exhausting the budget ladder. Without it, each
        # multi-step turn pays a full-history diagnosis call and shows the
        # "checking in" message (ENG-1155). Two such failures with no successful
        # verdict between them latch; a successful verdict clears it. Scoped to
        # this session unless the host shares it: Cowork rebuilds the session
        # per message, so without sharing a persistent failure diagnoses per
        # message.
        if config.shared_verifier_latch:
            latch_conn = config.llm_client.coding_provider.export_connection_info()
            self._verifier_latch = _shared_verifier_latch(
                latch_conn.provider,
                latch_conn.base_url,
                config.llm_client.coding_model,
                latch_conn.api_key,
            )
        else:
            self._verifier_latch = _VerifierLatch()
        self._context_pressure_threshold = s.context_pressure_threshold
        self._context_compaction_max_tokens = s.context_compaction_max_tokens
        self._max_consecutive_errors = s.max_consecutive_errors
        self._resilience_nudge_at = s.resilience_nudge_at
        self._llm = config.llm_client
        # The open model calls of the current turn: None before the first
        # turn, and a closed tracker that reports nothing once a turn ends.
        # Hosts poll `model_calls.snapshot()` to keep a turn alive while a
        # model call is silent (see anton.core.llm.liveness).
        self.model_calls: ModelCallTracker | None = None
        # Applied here, not only in LLMClient.from_settings: hosts that build
        # the client themselves (cowork-server) pass their settings to the
        # session, and this is how the deadline setting reaches their client.
        self._llm.model_call_idle_timeout_s = s.model_call_idle_timeout_s
        self._llm.model_response_headers_timeout_s = s.model_response_headers_timeout_s
        # The image role's model, by the same route (ENG-4024). The client's
        # own wins: `LLMClient.from_settings` already took it from settings.
        image_model = _named_model(getattr(s, "image_model", None))
        if image_model and not _named_model(getattr(self._llm, "image_model", None)):
            with contextlib.suppress(AttributeError):
                self._llm.image_model = image_model
        max_images = getattr(s, "max_images_per_turn", DEFAULT_MAX_IMAGES)
        # `generate_image` calls this turn, held to `max_images_per_turn`.
        # Reset at each turn's start.
        self._max_images_per_turn = (
            max_images if isinstance(max_images, int) and not isinstance(max_images, bool)
            else DEFAULT_MAX_IMAGES
        )
        self._images_this_turn = 0
        # The pad's generate_video() (ENG-6075): the configured model (no
        # default; a clip is billed by the second) and this turn's clips and
        # seconds, held to the two settings. Reset at each turn's start.
        self._video_model = _named_model(getattr(s, "video_model", None))
        self._max_video_clips_per_turn = _int_setting(
            getattr(s, "max_video_clips_per_turn", DEFAULT_MAX_VIDEO_CLIPS), DEFAULT_MAX_VIDEO_CLIPS)
        self._max_video_seconds_per_turn = _int_setting(
            getattr(s, "max_video_seconds_per_turn", DEFAULT_MAX_VIDEO_SECONDS), DEFAULT_MAX_VIDEO_SECONDS)
        self._video_clips_this_turn = 0
        self._video_seconds_this_turn = 0
        # The pad's generate_music(), generate_sfx() and speak() (ENG-6108): each
        # kind's configured model (no defaults) and the remembered voice, and this
        # turn's calls, held to one setting. Reset at each turn's start. A key the
        # settings leave out may come from the host's ANTON_AUDIO_* / ANTON_VOICEOVER_*.
        from anton.core.llm.audio import profile_from_env as audio_profile_from_env

        self._audio_profile = {
            **audio_profile_from_env(os.environ),
            **{key: v for key, field in AUDIO_SETTINGS_FIELDS.items() if (v := _named_model(getattr(s, field, None)))},
        }
        self._max_audio_calls_per_turn = _int_setting(
            getattr(s, "max_audio_calls_per_turn", DEFAULT_MAX_AUDIO_CALLS), DEFAULT_MAX_AUDIO_CALLS)
        self._audio_calls_this_turn = 0
        # Whether `generate_image` is offered, and the pad's helper with it:
        # None until `_settle_image_offer` decides, at each turn's start.
        self._image_offer: bool | None = None
        self._pad_image_offer = False
        self._self_awareness = config.self_awareness
        self._cortex = config.cortex
        self._episodic = config.episodic
        self._system_prompt_context = config.system_prompt_context
        self._output_dir = config.output_dir
        self._proactive_dashboards = config.proactive_dashboards
        self._act_first = config.act_first
        self._proactive_mode = config.proactive_mode is True
        self._user_progress = clean_user_progress(config.user_progress) if self._proactive_mode else None
        self._background_memory = config.background_memory
        self._memory_writes: set[asyncio.Task] = set()
        self._started_at = config.started_at
        self._mcp_sessions = list(config.mcp_sessions)
        self._extra_tools = config.tools
        self._tool_allowlist = config.tool_allowlist
        # Deferred tool bundles: tools tagged with `unlock_skill`
        # are held here, keyed by skill label, and registered only when that
        # skill is recalled. Populated in `_build_tools`.
        self._deferred_bundles: dict[str, list["ToolDef"]] = {}
        # Code Mode loopback host-tool RPC bridge state.
        self._tool_bridge: ToolBridgeServer | None = None
        self._bridge_recalled_skills: set[str] = set()
        self._code_mode_calls: list[dict] = []
        self._workspace = config.workspace
        self._browser_config = config.browser
        self._browser_state = None
        self._computer_config = config.computer
        self._computer_state = None
        self._turn_user_text: str | None = None
        self._tidy_browser = False
        self._site_lessons_config = config.site_lessons
        self._site_lessons_job = None
        self._data_vault = config.data_vault
        self._has_datasources_hint = config.has_datasources
        self._connector_usage_notes = config.connector_usage_notes
        # Kept so an artifact backend can be given the same project .env the
        # scratchpad gets; it is never applied to this process.
        self._workspace_env_overlay = config.workspace_env_overlay or {}
        self._live_app_host = config.live_app_host
        # The slugs generate_artifact is building now: the check after each
        # cell leaves their live apps alone, since the run launches them.
        self._live_apps_building: set[str] = set()
        self._console = config.console
        if self._console is None:
            # connect_new_datasource's interactive mode needs a terminal to
            # prompt in; without one, don't advertise it to the model (ENG-1849).
            from anton.tools import (
                CONNECT_DATASOURCE_TOOL,
                CONNECT_DATASOURCE_TOOL_NO_CONSOLE,
            )
            self._extra_tools = [
                CONNECT_DATASOURCE_TOOL_NO_CONSOLE
                if tool is CONNECT_DATASOURCE_TOOL
                else tool
                for tool in self._extra_tools
            ]
        # Repaired at the ingress every surface shares — desktop, the cloud pod
        # and the CLI all arrive here — so a conversation ENG-2420 already
        # poisoned starts replying again on its next turn instead of 400ing
        # forever. Count-preserving on purpose: `_seed_len` below and
        # `last_compaction`'s `covered_through` are positional, and the host
        # maps that count onto its OWN message list.
        self._history: list[dict] = (
            repair_replayed_tool_ids(list(config.initial_history))[0]
            if config.initial_history else []
        )
        # Seed length + the last compaction's own record (its summary text and
        # how many leading history messages it folded) — lets a host map the
        # compaction back onto its own message list (see `last_compaction`).
        self._seed_len = len(self._history)
        # Bumped whenever the history is swapped or rewritten: a page diff the
        # browser tool sends is only readable against a page still in it.
        self.history_generation = 0
        self._last_compaction: dict | None = None
        # Bookkeeping that keeps `covered_through` in the SEED's coordinates
        # while `_history` drifts away from them: each compaction replaces the
        # turns it folded with entries of its own, so the next one counts from
        # a shifted list. `_compaction_sealed` is the one-way door for when
        # history stops mirroring the seed at all (see `hard_truncate_history`).
        self._seed_covered = 0
        self._synthetic_prefix_len = 0
        self._compaction_sealed = False
        # The latest turn's messages, one segment per history list it wrote to
        # (see `turn_messages`). Set when a turn starts and frozen into one
        # copied segment when it ends, so a host reads them once the stream is
        # done. `_turn_open` is True only while `turn_stream` runs: a swap
        # outside a turn is not recorded.
        self._turn_segments: list[_TurnSegment] = []
        self._turn_open = False
        self._pending_memory_confirmations: list[Engram] = []
        self._turn_count = (
            sum(1 for m in self._history if is_user_turn(m))
            if config.initial_history
            else 0
        )
        self._history_store = config.history_store
        self._session_id = config.session_id
        self._harness = config.harness
        self._surface = _validated_surface(config.surface)
        self._ui_locale = validated_ui_locale(config.ui_locale)
        self._brand = parse_brand(config.brand)
        self._deployment_identity = (
            DeploymentIdentity.model_validate(config.deployment_identity)
            if config.deployment_identity is not None else None
        )
        if config.learned_memory_scope not in (None, *get_args(LearnedMemoryScope)):
            raise ValueError("unrecognized learned_memory_scope")
        # A host can share one memory store without naming a deployment.
        self._memory_shared = config.learned_memory_scope == "shared"
        self._learned_memory_scope = config.learned_memory_scope or "unavailable"
        if self._deployment_identity is None and config.learned_memory_scope in (None, "personal"):
            self._learned_memory_scope = None
        self.live_tool_peek = config.live_tool_peek
        self.tool_messages = config.tool_messages
        self.inline_visuals = config.inline_visuals is True
        self.preview_policy = (
            config.preview_policy if isinstance(config.preview_policy, PreviewPolicy) else DEFAULT_PREVIEW_POLICY
        )
        self.page_checker = config.page_checker
        self._user_id = _validated_account_id(config.user_id)
        self._organization_id = _validated_account_id(config.organization_id)
        # Per-turn token cost books (ENG-1288). Created and armed at each
        # turn's start; emitted and disarmed in the turn's finally. None
        # outside a turn.
        self._turn_cost: TurnCost | None = None
        self._cancel_event = asyncio.Event()
        self.escape_watcher: EscapeWatcher | None = None
        self._active_datasource: str | None = None
        # Resolved once, here, because tool registration reads
        # `supported_kinds` and `answer_hint` off the instance.
        # Host-injected first; a console-backed session (the real CLI,
        # chat.py passes console=console) falls back to CLIElicitor so it
        # always gets a working elicitor.
        #
        # Inject through `config.elicitor` — NEVER by setting
        # `session.elicitor` after construction. Registration below picks the
        # select_path variant from this value (full vs pick-only), so a late
        # setter leaves the model told there is no file browser while browse
        # would actually work at runtime: the capability exists and the agent
        # never learns it. That failure is silent in both directions, which is
        # what makes it worth a comment rather than a docstring.
        self.elicitor: Elicitor | None = config.elicitor
        if self.elicitor is None and config.console is not None:
            from anton.core.interaction.cli import CLIElicitor

            self.elicitor = CLIElicitor(config.console)
        # Out-of-band event path, attached for the duration of a
        # `turn_stream` turn only; None outside one.
        self.emitter = None
        # Text the user added while a turn runs (ENG-4194). The host calls
        # `add_user_input` from any thread; the tool loop shows unread entries
        # to the model at its next step boundary. Only unread entries are kept.
        self._user_input_lock = threading.Lock()
        self._user_inputs: list[dict] = []
        self._user_input_turn_running = False
        # Shown to the model by a call that has not completed yet. They count
        # as unread until it does: a failed or cancelled call returns them.
        # Each entry also holds the history block that carried it.
        self._user_inputs_in_flight: list[dict] = []
        # What this turn has taken so far, against the per-turn limits.
        self._user_input_count = 0
        self._user_input_bytes = 0
        # Texts the model has read this turn, for the completion check.
        self._user_inputs_seen: list[str] = []
        # Per-turn marker on the user_addition tags.
        self._user_input_marker = secrets.token_hex(8)
        # Extra model rounds this turn took because the model finished with
        # added text still unread. Capped by `_MAX_USER_INPUT_ROUNDS`.
        self._user_input_rounds = 0
        # Called with the ids just shown to the model, so the host can mark
        # them read. Runs on the event loop; must not block.
        self.on_user_input_read: Callable[[list[str]], None] | None = None
        # Called once at turn start, before any model call, when the turn
        # starts taking added text. Runs on the event loop; must not block.
        self.on_user_input_ready: Callable[[], None] | None = None
        self.question_count = 0
        # Seconds spent waiting on humans during the current tool dispatch,
        # subtracted from the tool's reported elapsed time.
        self.answer_wait_s = 0.0
        # The write relay's control address (`write_relay_url`). With it, and
        # an elicitor that takes approval cards (`asks_approvals`), the
        # session offers `approve_held_write`.
        # `isinstance` so a MagicMock settings object reads unset.
        relay_url = getattr(s, "write_relay_url", None)
        self._write_relay_url: str | None = (relay_url.strip() or None) if isinstance(relay_url, str) else None
        # Holds a cell that changes a database, existing files, or data behind
        # an HTTP API until the user approves it (`hold_unapproved_write`).
        # Only when the host turns `write_approval` on; `is True` so a
        # MagicMock settings object reads off.
        self._write_gate: WriteGate | None = None
        if getattr(s, "write_approval", False) is True:
            listed = getattr(s, "write_approval_http", "")
            # The relayed hosts count only with a relay to hold their writes,
            # so a stray hosts setting never drops a card.
            relayed = getattr(s, "write_relay_hosts", "") if self._write_relay_url else ""
            http_rules = parse_http_write_rules(listed if isinstance(listed, str) else "")
            relayed_hosts = parse_relay_hosts(relayed if isinstance(relayed, str) else "")
            self._write_gate = WriteGate(
                http_rules=http_rules,
                relayed_hosts=relayed_hosts,
                unchecked=unchecked_mode(
                    getattr(s, "write_approval_unchecked", "all"), relay_url=self._write_relay_url,
                    relayed_hosts=relayed_hosts, http_rules=http_rules,
                ),
            )

        coding_provider = config.llm_client.coding_provider
        coding_conn = coding_provider.export_connection_info()
        # The live key, so a pad can follow a credential renewed after it
        # started. Only a real coroutine method qualifies: a provider without
        # one, or a test double, leaves the pad on the exported key.
        key_supplier = getattr(coding_provider, "current_api_key", None)
        if not inspect.iscoroutinefunction(key_supplier):
            key_supplier = None
        self._internet_research_enabled = config.internet_research_enabled
        # classify() labels texts with Jev, which only the MindsHub gateway serves.
        self._classify_enabled = (
            getattr(s, "classify_jev", "on") == "on"
            and classify_base_url(coding_conn.base_url or "") == ENDPOINT_MINDSHUB
        )
        self._scratchpad_web_search_enabled = getattr(s, "scratchpad_web_search", "on") == "on"
        # The host's own search provider (Exa, an Exa-compatible server, or
        # Brave), for the fallback tool and the pad's web_search() on a model
        # without native search (ENG-6076). Its key is scrubbed from all output.
        from anton.core.tools.web_tools import SEARCH_KEY_LABELS, external_search_config, private_search_allowed
        from anton.utils.datasources import register_provider_secret

        external_search = external_search_config(
            self._settings, allow_private=private_search_allowed(self._surface),
        )
        # The fallback tool reads the settings; only a pad whose model has no
        # native search gets the provider, and with it the key, which is then
        # scrubbed from all output until this session closes.
        pad_search = (
            external_search
            if external_search is not None and not _has_native_web_search(coding_provider)
            else None
        )
        self._release_search_secret = (
            register_provider_secret(SEARCH_KEY_LABELS[pad_search.provider], pad_search.api_key)
            if pad_search is not None
            else None
        )
        self._scratchpads = ScratchpadManager(
            runtime_factory=config.runtime_factory,
            coding_provider=coding_conn.provider,
            coding_model=config.llm_client.coding_model,
            coding_api_key=coding_conn.api_key or "",
            coding_api_key_supplier=key_supplier,
            coding_base_url=coding_conn.base_url or "",
            coding_flavor=coding_conn.flavor,
            cells=config.cells,
            workspace_path=config.workspace.base if config.workspace else None,
            session_id=config.session_id,
            data_vault=config.data_vault,
            workspace_env_overlay=config.workspace_env_overlay,
            cell_sandbox=config.cell_sandbox,
            seatbelt_sandbox=config.seatbelt_sandbox,
            internet_research_enabled=config.internet_research_enabled,
            classify_enabled=self._classify_enabled,
            scratchpad_web_search_enabled=self._scratchpad_web_search_enabled,
            image_model=_named_model(getattr(self._llm, "image_model", None)),
            video_model=self._video_model,
            audio_profile=self._audio_profile,
            artifact_staging_root=config.artifact_staging_root,
            preview_policy=self.preview_policy,
            external_search=pad_search,
        )
        # Sandboxed without live apps, nothing starts an app backend, so the
        # artifact tools and the prompt offer html-apps only.
        from anton.core.artifacts.live_app_slots import fullstack_offered

        self._fullstack_offered = fullstack_offered(config.cell_sandbox)
        self._app_backends_reachable = config.app_backends_reachable

        self.tool_registry = ToolRegistry()
        # Procedural memory: brain-inspired skills (Stage 1 = declarative).
        # Lives at ~/.anton/skills/<label>/. The recall_skill tool retrieves
        # entries on demand and increments per-stage usage counters.
        self._skill_store = SkillStore(
            root=getattr(s, "skills_root", None),
            extra_roots=getattr(s, "skills_extra_roots", None),
            artifact_roots=getattr(s, "skills_artifact_roots", None),
        )
        # label -> whether it can be recalled (`_skill_available`).
        self._skill_availability: dict[str, bool] = {}
        # Where `create_skill_draft` stages skills the agent builds. None means
        # the host stages none, and the tool is not registered at all.
        self._skill_drafts_root = getattr(s, "skill_drafts_root", None)
        # Slugs of artifacts this turn created, generated, updated or edited
        # through the scratchpad, recorded by the artifact tool handlers as
        # they run. A host builds the turn's artifact cards from this rather
        # than diffing the artifacts directory, which other chats' turns write
        # into as well (`tool_handlers.changed_by_others`).
        # Reset at the top of every turn.
        self._artifacts_touched: set[str] = set()
        # The running turn, among the other chats' on the same artifacts folder.
        self._artifact_turn: ArtifactTurn | None = None
        # False once a snapshot around one of this turn's cells could not
        # read the artifacts folder or an entry in it, so an edit there may
        # be missing from `_artifacts_touched`
        # (`tool_handlers.snapshot_cell_artifacts`). Reset every turn.
        self._artifacts_touched_complete = True
        # (artifact slug, page) -> how that page last fared in a browser this
        # turn (`passed`, `failed` or `unverified`), from generate_artifact
        # and the checks after each cell. On a sandboxed deployment the turn
        # ends with a line for each artifact with a page that did not pass.
        # Reset every turn.
        self._page_checks: dict[PageKey, RenderStatus] = {}
        self._geography_requirements: dict[PageKey, GeographyRequirement] = {}
        self._artifact_geography_request = ""
        # The pages whose findings an unverified check already listed for
        # the agent this turn, in a cell's result or in generate_artifact's
        # `checks_skipped`. A later unverified check of such a page lists
        # none (`tool_handlers.check_cell_artifacts`). Reset every turn.
        self._unverified_findings_listed: set[PageKey] = set()
        # The repair cells each page used this turn: cells that changed a
        # page whose last check this turn failed. A page gets
        # `tool_handlers.REPAIR_CELLS` of them (`check_cell_artifacts`).
        # Reset every turn.
        self._repair_cells: dict[PageKey, int] = {}
        # The pages a check this turn left with no repair cells and failed, or
        # unverified after an edit, put back or not. Never cleared within the
        # turn: while it is non-empty the completion check is skipped, since
        # its rounds would edit such a page again. generate_artifact refuses
        # such a page's artifact, and a cell's change to the page is written
        # back (`tool_handlers.check_cell_artifacts`). Reset every turn.
        self._out_of_repairs: set[PageKey] = set()
        # The views the check that failed a page this turn measured, kept
        # until the page passes. Until then, a check of the page that no
        # longer finds one of them fails, even after an unverified check in
        # between (`tool_handlers._check_pages`). Reset every turn.
        self._failed_views: dict[PageKey, tuple[CheckedView, ...]] = {}
        # Each artifact's main page as the turn found it, the render check's
        # comparison of each page with it, and the pages anton put back
        # (`page_copies.TurnPages`). Reset every turn.
        self._turn_pages = TurnPages()
        # Set once the model refused a request carrying render-check
        # screenshots and took it without them
        # (`_confirm_render_screenshots_refused`). From then on the checks'
        # findings reach the agent without a screenshot, for the rest of the
        # session; `tool_handlers.render_screenshots_refused` reads it.
        # generate_artifact sets it too when the model refused its retry's
        # screenshot (`engine._run_loop`).
        self._render_screenshots_refused = False
        # The same, for builder models generate_artifact runs on that the agent
        # doesn't (`tool_handlers._builder_model`), one entry per model.
        self._builder_screenshots_refused: set[str] = set()
        # Set once the model refused a request carrying an image a tool
        # returned (what `read_image` loaded) and took it without that image
        # (`_confirm_tool_images_refused`). From then on `read_image` answers
        # in text instead of sending another image the model would refuse;
        # `tool_handlers.images_refused` reads it. Render screenshots keep
        # their own flag above: one corrupt file draws a
        # refusal from a model that takes images too.
        self._images_refused = False
        # Cerebellum: supervised error learning over scratchpad cells.
        # Buffers errored/warning cells across the turn, runs one diff
        # call at end-of-turn, and encodes lessons via cortex.encode(),
        # or queues them for confirmation when the encoding gate says so.
        # Wired into the dispatcher's observer list below.
        self._cerebellum = Cerebellum(
            cortex=self._cortex,
            llm=self._llm,
            queue_for_confirmation=self._queue_memory_confirmations,
        )
        # Anterior Cingulate Cortex: turn-level pattern detection.
        # Where the cerebellum looks at one cell and asks "did this
        # cell do what it claimed", the ACC looks at the whole turn
        # and asks "is the same failure pattern firing more than
        # once". Emit points are scattered (scratchpad dispatcher,
        # tool dispatch, history-repair, round-cap) rather than
        # routed through the scratchpad observer list, because most
        # of what the ACC watches isn't scratchpad-scoped. The
        # session holds the reference; emit sites call
        # `session._acc.observe(kind, detail, ...)` directly.
        #
        # has_similar_lesson: cheap substring check against the
        # current rules.md content. Avoids re-encoding the same
        # rule every turn. Embedding similarity is a v2 upgrade.
        # Checks the operator's read-only layer too, so a rule it
        # already gives every turn isn't copied into the person's tier.
        def _acc_has_similar(rule: str) -> bool:
            probe = (rule or "")[:60].lower()
            if not probe:
                return False
            cortex = getattr(self, "_cortex", None)
            for tier in ("managed_hc", "global_hc"):
                hc = getattr(cortex, tier, None) if cortex else None
                if hc is None:
                    continue
                try:
                    existing = hc.recall_rules() or ""
                except Exception:
                    continue
                if probe in existing.lower():
                    return True
            return False

        self._acc = AnteriorCingulate(has_similar_lesson=_acc_has_similar)
        # ANTON_ACC_MODE controls how aggressively ACC affects the
        # turn. Mirrors ANTON_MEMORY_MODE for shape consistency:
        #   "off"     — ACC observes nothing (skipped at every emit site).
        #   "passive" — Layer 1: lessons drain to memory at end-of-turn,
        #               next turn's system prompt picks them up. No
        #               surface-area on the turn loop.
        #   "active"  — Layer 2 (DEFAULT): ALSO inject lessons inline as
        #               text blocks in tool_results so the LLM sees them on
        #               the very next round and can self-correct mid-task.
        #               Stronger signal; the nudge is clearly labelled as an
        #               automatic self-check (not a user instruction). Set
        #               ANTON_ACC_MODE=passive to revert to learn-next-turn,
        #               or =off to disable, if it ever causes trouble.
        _mode_raw = os.environ.get("ANTON_ACC_MODE", "active").strip().lower()
        self._acc_mode = _mode_raw if _mode_raw in ("off", "passive", "active") else "active"
        # Scratchpad observers — list of objects with on_pre_execute /
        # on_post_execute. Fired around every scratchpad exec, by
        # handle_scratchpad and by the inline streaming exec alike.
        # The runtime never sees this list; observation lives at the
        # dispatcher layer to keep local/remote runtimes interchangeable.
        # ACC is intentionally NOT in this list — its emit footprint
        # is broader than scratchpad cells (it also needs to see tool
        # calls, history repairs, the round cap), so it's wired via
        # direct `session._acc.observe(...)` at each emit site.
        self._scratchpad_observers: list = [self._cerebellum]
        self._explainability_store = (
            ExplainabilityStore(config.workspace.base) if config.workspace is not None else None
        )
        self._active_explainability: ExplainabilityCollector | None = None
        # Per-turn guard: set to True by the recovery helpers or the
        # proactive pressure check after they summarize history; reset
        # at the start of each turn. Prevents double-summarization when
        # the post-recovery response still reports high pressure.
        self._compacted_this_turn = False
        # Failed proactive compactions this turn. Past `_MAX_COMPACTION_FAILURES`
        # none is attempted until the next turn.
        self._compaction_failures_this_turn = 0
        # Tool round of this turn's latest compaction attempt, None before one.
        self._last_compaction_round: int | None = None
        # Backends launched via the launch_backend tool. Keyed by
        # artifact slug; each entry holds the asyncio.subprocess.Process
        # plus its port. Reaped in close() so backend processes don't
        # outlive the chat session.
        self._tracked_backends: dict[str, dict] = {}

        # Resolve web tool routing once per session. ``_native_web_tools`` is
        # the set the planning provider will execute server-side (passed
        # through every ``plan*`` call); ``_fallback_web_tools`` is the set
        # we run ourselves via handler-dispatched ToolDefs (registered in
        # ``_build_core_tools``). The two sets are disjoint by construction.
        # Zero data retention (`scratchpad_web_search` off) refuses the
        # provider-side search too, so it drops both here whatever the host set.
        web_allowed = config.internet_research_enabled and self._scratchpad_web_search_enabled
        desired_web: set[str] = set()
        if config.web_search_enabled and web_allowed:
            desired_web.add("web_search")
        if config.web_fetch_enabled and web_allowed:
            desired_web.add("web_fetch")
        provider_native = self._llm.planning_provider.native_web_tools()
        self._native_web_tools: set[str] = desired_web & provider_native
        self._fallback_web_tools: set[str] = desired_web - provider_native
        # Whether the gateway dropped web search from the last call that offered it.
        self._web_search_dropped = False

    @property
    def history(self) -> list[dict]:
        return self._history

    def turn_messages(self) -> list[dict]:
        """Every message the latest turn appended to history, in order.

        Compaction and hard truncation replace `history` with a new list that
        no longer holds the turn's earlier messages, so a slice of `history`
        taken from the turn's start would drop them, or keep a tool_result
        whose tool_use was folded away. This reads each list the turn wrote to
        from where the turn started writing to it.

        Without a swap it equals `history[n:]`, where n is the history length
        when the turn started, so it includes the turn's own user input. Empty
        before the first turn. Fixed once the turn ends: later appends or
        rewrites of `history` (a CLI command between turns, the next turn's
        compaction before it starts) do not change it.
        """
        return [
            message
            for segment in self._turn_segments
            for message in segment.messages[segment.start:segment.end]
        ]

    @property
    def act_first(self) -> bool:
        """The "act first, ask later" setting this session was built with."""
        return self._act_first

    @property
    def artifacts_touched(self) -> set[str]:
        """Slugs this turn created, generated, updated or edited through the scratchpad.

        A copy: a host reads this after the turn to decide which artifacts to
        surface, and must not be able to mutate the session's own record.
        """
        return set(self._artifacts_touched)

    @property
    def artifacts_touched_complete(self) -> bool:
        """Whether `artifacts_touched` names every artifact this turn's cells
        edited. False once a snapshot around a cell could not read the
        artifacts folder or an entry in it, since an edit there goes unseen;
        a host should then diff the whole artifacts folder instead.
        """
        return self._artifacts_touched_complete

    def _unverified_page_lines(self) -> list[str]:
        """The lines that end the turn's final message on a sandboxed
        deployment: one per artifact with a page that failed its last browser
        check this turn, or that no check verified where the deployment has
        one, then what the turn put back, broke, blanked or removed against
        the pages as it found them
        (`TurnPages.end_lines`). Written by anton, not the model, so the
        user hears it whatever the reply claims. Empty without a sandbox:
        there each cell's check (`tool_handlers._check_pages`) already tells
        the agent which page failed or was not checked in a browser."""
        turn_pages = getattr(self, "_turn_pages", None)
        # A page put back with no status known for it leaves no record in
        # `_page_checks` (`record_page_checks(restored=)`), and still gets its line.
        if not self._page_checks and (turn_pages is None or not turn_pages.has_restored()):
            return []
        sandboxed = cell_sandbox_of(self._scratchpads) is not None
        if not sandboxed:
            return []
        store = resolve_artifact_store(self)
        return [
            *page_check_lines(
                store, checks=self._page_checks, sandboxed=sandboxed, page_checker=page_checker_of(self),
            ),
            *(turn_pages.end_lines(store, checks=self._page_checks) if turn_pages is not None else []),
        ]

    @property
    def memory_read(self) -> MemoryRead | None:
        """The learned memory this session's latest turn put in front of the
        model (Cortex.memory_read). A host reads it after the turn to record
        it. None without a Cortex, or before the first turn built its prompt.
        """
        if self._cortex is None:
            return None
        pinned = self._memory_pin().get("read")
        return pinned if pinned is not None else self._cortex.memory_read

    def recalled_preferences(self) -> str:
        """The rules and identity this conversation's system prompt recalled
        from memory (Cortex.prompt_preferences, pinned with the prompt).

        The text the latest prompt was built with, so a compaction later in
        the turn, which drops the pin, leaves it as the prompt still has it.
        "" without a Cortex, before the first turn built its prompt, and when
        the pin that prompt used holds no such text.
        """
        if self._cortex is None:
            return ""
        return self._prompt_preferences

    def _memory_pin(self, *, refresh: bool = False) -> dict:
        """The memory and workspace text this conversation's prompt was first built with, by part.

        Both sit ahead of the whole conversation in the request, and end-of-turn
        consolidation or a new file changes them after most turns, which re-wrote the
        conversation to the prompt cache. Changes reach the prompt from the next conversation.
        """
        if refresh or self._memory_pin_values is None:
            # Shared by id: the host builds a session per message.
            sid = self._session_id
            pin = self._memory_pin_values
            if pin is None and sid:
                pin = _MEMORY_PINS.get(sid)
            if pin is None and sid:
                # A new process (every cloud turn, or after a restart) starts from the saved copy.
                pin = self._load_memory_pin()
            # A change of learned-memory scope must reach the prompt at once.
            scope = getattr(self, "_learned_memory_scope", None)
            # Read permission is independent of write mode (a comparison can
            # read). A rewrite in another conversation invalidates memory,
            # including the scratchpad text. Disk pins only contain file names.
            revision_of = getattr(self._cortex, "pin_revision", None)
            revision = revision_of(read_learned=scope not in ("off", "unavailable")) if revision_of else None
            if pin is None or pin.get("scope") != scope:
                pin = {"scope": scope}
            elif pin.get("revision") != revision:
                pin = {k: pin[k] for k in ("scope", "workspace") if k in pin}
            pin["revision"] = revision
            if sid:
                _MEMORY_PINS[sid] = pin
                _MEMORY_PINS.move_to_end(sid)
                while len(_MEMORY_PINS) > _MEMORY_PINS_MAX:
                    _MEMORY_PINS.popitem(last=False)
            self._memory_pin_values = pin
        return self._memory_pin_values

    def _set_memory_pin(self, part: str, value: object) -> None:
        self._memory_pin()[part] = value

    def _save_memory_pin(self) -> None:
        pin = self._memory_pin()
        if self._scratchpads is not None and "workspace" in pin:
            saved = {"scope": pin.get("scope"), "workspace": pin["workspace"]}
            self._scratchpads.write_conversation_text(_MEMORY_PIN_FILE, json.dumps(saved))

    def _load_memory_pin(self) -> dict | None:
        text = self._scratchpads.read_conversation_text(_MEMORY_PIN_FILE)
        try:
            data = json.loads(text) if isinstance(text, str) and text else None
        except ValueError:
            return None
        if not isinstance(data, dict):
            return None
        names = valid_workspace_names(data.get("workspace"))
        scope = data.get("scope")
        if names is None or not (scope is None or isinstance(scope, str)):
            return None
        return {"scope": scope, "workspace": names}

    def _drop_memory_pin(self) -> None:
        self._memory_pin_values = None
        if self._session_id:
            _MEMORY_PINS.pop(self._session_id, None)
        if self._scratchpads is not None:
            # An empty record is no pin: the next turn builds the prompt afresh.
            self._scratchpads.write_conversation_text(_MEMORY_PIN_FILE, "")

    @property
    def last_compaction(self) -> dict | None:
        """Result of the last history compaction this session ran, or None.

        `summary`: the compacted message content, verbatim (re-seed it as
        history[0] next turn so it gets recognized and extended, not
        resummarized). `covered_through`: how many of `initial_history`'s
        messages are now folded into it — map this count onto your own
        message list to find the cutoff.

        A snapshot written when the compaction succeeded, not read back from
        `_history[0]` on demand: the last-resort marker overwrites that slot
        without recording a compaction, so a late read would pair an earlier
        compaction's count with the marker's "no summary is available" text.
        """
        return self._last_compaction


    def _note_latch_class(self, failure: str) -> None:
        """Record one no-verdict class: accumulated for the books, last for the
        window.

        "mixed" once the classes differ, so attribution never depends on which
        failure arrived last. A denial is the exception and STAYS the reason: it
        is the only class the user can act on, one call failing another way is
        no evidence the wallet was topped up, and the re-probe turn books its
        own class anyway, so nothing is lost by keeping the actionable label.
        """
        self._verifier_latch.last_no_verdict = failure
        current = self._verifier_latch.reason
        if current == "denied" or failure == "denied":
            self._verifier_latch.reason = "denied"
        elif not current or current == failure:
            self._verifier_latch.reason = failure
        elif current != "mixed":
            self._verifier_latch.reason = "mixed"

    def _record_root_cause(
        self, tool_ok: bool | None, reason: str, result_text: str
    ) -> None:
        """Classify one tool failure into the session ledger (ENG-1492).

        MEASUREMENT ONLY. This must never change what the turn does — it exists
        so ENG-1531's thresholds can come from data rather than from the single
        ENG-836 trace, and so "is a wall-repeat population large enough to
        justify a breaker at all" becomes answerable.

        Keyed on the handler's own `ToolOutcome.reason` (ENG-1276), falling back
        to the result text only to record that the reason was MISSING — that
        path lands in `unclassified`, which no trip rung can read. Guarded whole
        because a reporting side-effect must never be able to fail a turn.
        """
        if tool_ok is None:
            # Unmigrated handler: it signals failure by RETURNING an error
            # string, so `ok` is None and the legacy substring match is the only
            # verdict available. Dropping these entirely was the defect —
            # `reason_coverage` then reported 1.0 by excluding the uncovered
            # population from its own denominator, i.e. the metric that exists
            # to expose under-coverage could not. Measured: a turn with 1
            # migrated and 3 unmigrated failures reported coverage 1.0.
            #
            # Counted as `unclassified`, which is not trip-eligible — the text
            # is prose the model can influence, which is the ENG-1276 defect one
            # level up, so it must never create a wall.
            # The predicate is INSIDE the guard on purpose. No reachable crash
            # exists today (`result_text` is only ever `str` or `list`, both safe
            # for `in`), but "guarded whole" is the claim the whole
            # no-behaviour-change argument rests on, and a claim that is only
            # almost true is the kind that rots quietly. #348 review.
            try:
                if not _legacy_looks_like_failure(result_text or ""):
                    return
                self._root_causes.add(
                    classify_root_cause("", result_text or "")
                )
            except Exception:
                # Count it, don't just log it — `logger.debug` is not emitted in
                # production, so a systematically broken classifier would be
                # indistinguishable from a turn where nothing failed.
                #
                # Both guards deliberately carry NO `pragma: no cover`: the
                # wiring tests execute them, and excluding them would hide a
                # removed `note_error()` from a coverage gate — the same silent
                # hole this counter exists to close. #348 review.
                self._root_causes.note_error()
                logger.debug("root-cause classification failed", exc_info=True)
            return
        if tool_ok is not False:
            return
        try:
            self._root_causes.add(
                classify_root_cause(reason or "", result_text or "")
            )
        except Exception:
            self._root_causes.note_error()
            logger.debug("root-cause classification failed", exc_info=True)

    def _apply_error_tracking(
        self,
        result_text: str,
        tool_name: str,
        error_streak: dict[str, int],
        resilience_nudged: set[str],
        ok: bool | None = None,
        reason: str = "",
    ) -> str:
        """Track consecutive errors per tool and append nudge/circuit-breaker messages.

        ``ok`` is the handler's own verdict (see ``ToolOutcome``, ENG-1276).
        When present it decides outright — the tool knew whether it failed and
        the result never needed to be re-classified by reading it. ``None``
        means an unmigrated handler: fall back to the legacy substring match,
        and log when that fallback classifies an error so the remaining call
        sites are discoverable. The substring match misclassifies in both
        directions — a success printing "0 records failed" increments the
        streak, and a genuine failure using none of the five phrases RESETS
        it, which is how the ENG-836 driver ping-pong (interleaved false
        "successes") kept the breaker asleep at ~4.95M tokens.
        """
        if ok is not None:
            is_error = not ok
        else:
            is_error = any(
                marker in result_text
                for marker in (
                    "[error]",
                    "Task failed:",
                    "failed",
                    "timed out",
                    "Rejected:",
                )
            )
            if is_error:
                logger.info(
                    "tool-failure classified by text fallback for '%s' — "
                    "handler not yet migrated to ToolOutcome (ENG-1276)",
                    tool_name,
                )
        if is_error:
            error_streak[tool_name] = error_streak.get(tool_name, 0) + 1
        else:
            error_streak[tool_name] = 0
            resilience_nudged.discard(tool_name)

        streak = error_streak.get(tool_name, 0)
        # A read-only refusal is final: the nudge to "try another way" would send the model hunting for a write.
        if (
            streak >= self._resilience_nudge_at
            and tool_name not in resilience_nudged
            and reason != FOREIGN_ARTIFACT_REASON
        ):
            nudge = self._select_resilience_nudge(tool_name, result_text, reason)
            if not getattr(self, "_internet_research_enabled", True):
                nudge = _NO_INTERNET_NUDGES.get(nudge, nudge)
            elif nudge == SCRATCHPAD_INSTALL_NUDGE and not getattr(self, "_scratchpad_web_search_enabled", True):
                nudge = NO_INTERNET_SCRATCHPAD_INSTALL_NUDGE  # Same text minus web_search().
            if (
                nudge in (SCRATCHPAD_INSTALL_NUDGE, NO_INTERNET_SCRATCHPAD_INSTALL_NUDGE)
                and not getattr(self, "_classify_enabled", True)
            ):
                nudge = nudge.replace("classify, classify_yes_no, ", "")  # Not globals here either.
            if nudge:
                result_text += nudge
                resilience_nudged.add(tool_name)

        if streak >= self._max_consecutive_errors:
            result_text += (
                f"\n\n{ANTON_NOTE} The '{tool_name}' tool has failed {self._max_consecutive_errors} times "
                "in a row. Stop retrying this approach. Either try a completely different "
                "strategy or tell the user what's going wrong so they can help."
            )

        return result_text

    @staticmethod
    def _select_resilience_nudge(tool_name: str, result_text: str, reason: str = "") -> str:
        """Pick the right soft-nudge for a repeated failure.

        The generic RESILIENCE_NUDGE is scrape/fetch advice ("try a public
        API / archive.org / different headers"). That actively misdirects a
        scratchpad failure: a cell that's too big or too slow doesn't need a
        different data source, it needs to be chunked or scoped down. Route
        scratchpad failures to size/timeout-specific guidance by inspecting
        the error text; a generic scratchpad error (e.g. a SyntaxError) and
        every non-scratchpad tool keep the generic nudge.
        """
        if tool_name != "scratchpad":
            return RESILIENCE_NUDGE
        low = result_text.lower()
        # An install/missing-module failure is neither a size nor a liveness
        # problem — checked before both: the legacy mid-install kill wording
        # also contains "liveness", and install errors contain "killed"/
        # "timed out"-adjacent words (ENG-1275). Keyed on the interpreter's
        # own exception name and install_packages' message prefixes, never on
        # the hint text — a hint reword must not silently kill this route
        # (ENG-1635). "auto-install" keeps matching old-version workers.
        if (
            "modulenotfounderror" in low
            or low.startswith(("install failed", "install timed out", "install refused"))
            or "auto-install" in low
        ):
            return SCRATCHPAD_INSTALL_NUDGE
        # A silence/liveness kill means the worker looked dead — "make the
        # cell smaller" is exactly the wrong advice there (ENG-578: it taught
        # per-item LLM round-trips). A budget kill that produced no output is
        # ambiguous (stuck vs silently heavy) and gets its own honest nudge.
        # Only a budget kill that WAS producing output genuinely means too
        # heavy. "inactivity" keeps matching kills reported by remote/
        # old-version workers. Order matters: both specific messages also
        # contain "timed out"-adjacent words, so they must not fall through
        # to the too-heavy branch.
        if "liveness" in low or "inactivity" in low:
            return SCRATCHPAD_STUCK_NUDGE
        if "without producing any output" in low:
            return SCRATCHPAD_SILENT_TIMEOUT_NUDGE
        if "timed out" in low:
            return SCRATCHPAD_TIMEOUT_NUDGE
        # Match the empty-code dispatcher message specifically — generic
        # phrases like "too large"/"truncated" appear in unrelated errors
        # (e.g. a MySQL "Data truncated for column" warning) and would
        # misfire the chunking advice.
        if "argument was empty" in low:
            return SCRATCHPAD_SIZE_NUDGE
        # Missing code is not a size problem. The streak counts every
        # scratchpad failure, so a result without its own note gets the
        # single-call one, never a claim of repeats.
        if reason == "scratchpad_missing_code":
            if CODELESS_NOTE_MARK in low:
                return ""
            return codeless_exec_note("missing", repeat=False)
        # Other scratchpad failures (syntax/runtime errors): the generic
        # "you've failed twice, change approach" nudge still applies — only
        # the size/timeout cases get specialised advice.
        return RESILIENCE_NUDGE

    def repair_history(self) -> None:
        """Fix dangling tool_use blocks left by mid-stream cancellation.

        The Anthropic API requires every tool_use to be followed by a
        tool_result.  If we cancelled mid-turn, the last assistant message
        may contain tool_use blocks with no corresponding tool_result in
        the next message.  Append synthetic tool_results so the
        conversation can continue.
        """
        if not self._history:
            return
        last = self._history[-1]
        if last.get("role") != "assistant":
            return
        content = last.get("content")
        if not isinstance(content, list):
            return
        tool_ids = [
            block["id"]
            for block in content
            if isinstance(block, dict) and block.get("type") == "tool_use"
        ]
        if not tool_ids:
            return
        self._append_history(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tid,
                        "content": "Cancelled by user.",
                    }
                    for tid in tool_ids
                ],
            }
        )

    def _persist_history(self) -> None:
        """Save current history to disk if a history store is configured."""
        if self._history_store and self._session_id:
            self._history_store.save(self._session_id, self._history)

    # ── History append helpers ─────────────────────────────────────────
    #
    # Most chat APIs require `messages` to alternate user / assistant
    # roles strictly:
    #
    #   • Anthropic — rejects two same-role messages back-to-back
    #     with a 400.
    #   • Mistral, Groq, and most "OpenAI-compatible" relays (mdb.ai,
    #     Together.ai, Fireworks, llama.cpp servers) — same.
    #   • OpenAI proper — technically tolerates non-alternating, but
    #     model output quality drops when fed consecutive same-role
    #     turns; the model tends to fold them together or treat the
    #     second as an interruption.
    #
    # Anton appends to history from a dozen places — tool_results,
    # SYSTEM-recovery prompts, intermediate assistant text, etc. —
    # and the auto-retry path used to be able to slip two user
    # messages in a row (a synthetic tool_result append + a
    # SYSTEM-recovery append back-to-back), which any strict
    # provider rejects.
    #
    # Centralising every append through `_append_history` enforces
    # the alternation invariant at the source — *before* any provider
    # sees the messages — so clean output is portable across every
    # provider we support today and any we add tomorrow. When the
    # new message has the same role as the previous one, the helper
    # merges them rather than pushing a new entry. The merge is
    # content-shape-aware: list-of-blocks + list-of-blocks →
    # concatenated list, string + string → list-of-text-blocks,
    # mixed shapes get normalised to a list-of-blocks (the form
    # every chat API accepts for both roles).

    def _start_turn_segments(self) -> None:
        """Mark the turn's start: its messages begin at the end of history."""
        self._turn_segments = [
            _TurnSegment(messages=self._history, start=len(self._history))
        ]
        self._turn_open = True

    def _close_turn_segments(self) -> None:
        """Mark the turn's end: freeze its messages and release the lists.

        The turn's messages are copied into one segment, so the session no
        longer holds the history lists a swap replaced, and edits to `history`
        between turns do not reach `turn_messages`.
        """
        self._turn_segments = [_TurnSegment(messages=self.turn_messages(), start=0)]
        self._turn_open = False

    def _replace_history(self, *, messages: list[dict]) -> None:
        """Make `messages` the session's history.

        Every swap of the history list goes through here. During a turn the
        outgoing list stays in `_turn_segments` (anton never writes to it
        again), and the new list starts a segment at its current end, so
        `turn_messages` still returns the rows the swap folded away. Recorded
        at the swap rather than by the host watching events, so rows anton
        appends before its next yield are kept too.
        """
        if self._turn_open:
            self._turn_segments.append(
                _TurnSegment(messages=messages, start=len(messages))
            )
        self._history = messages
        self.history_generation += 1

    def _claim_merged_message(self, *, replaced: dict) -> None:
        """Move a merged message into the turn's current segment.

        Right after a swap the new list's last message sits just before the
        segment's start: the swap carried it over from the outgoing list, or
        made it (the summary, or the hard-truncation separator). When
        `_append_history` merges a message into it, the merged message holds
        content this turn added, so the segment starts one message earlier.
        If the outgoing list's last turn message is the one replaced, its
        segment stops before it, so the message is not read twice.
        `hard_truncate_history` claims the carried-over message the same way
        when it stubs a tool_result in the turn's last message.

        The first segment is left alone: a merge into the last seeded message
        (the turn's user input after a seed that ends with a user message) is
        not this turn's, and `turn_messages` stays equal to the plain slice.
        """
        if not self._turn_open or len(self._turn_segments) < 2:
            return
        current = self._turn_segments[-1]
        if current.start != len(self._history):
            return
        current.start -= 1
        written = self._last_written_segment()
        if written is not None and written.messages[written.stop - 1] is replaced:
            written.end = written.stop - 1

    def _last_written_segment(self) -> _TurnSegment | None:
        """The latest segment before the current one that holds a message.

        Walks past a segment that holds none: two swaps on one planning call
        leave the first swap's list with nothing appended.
        """
        for segment in reversed(self._turn_segments[:-1]):
            if segment.stop > segment.start:
                return segment
        return None

    @staticmethod
    def _coerce_to_block_list(content) -> list[dict]:
        """Normalise a message's content into a list of blocks.

        Strings become a single ``{"type": "text", "text": ...}``.
        Existing block lists pass through unchanged. Anything else
        (None, dicts) is wrapped sensibly.
        """
        if isinstance(content, list):
            return list(content)
        if isinstance(content, str):
            return [{"type": "text", "text": content}]
        if isinstance(content, dict):
            return [content]
        return []

    def _append_history(self, msg: dict) -> None:
        """Append `msg` to history, preserving role alternation.

        If the previous message has the same role, merge the new
        content INTO the previous message instead of pushing a fresh
        entry. The merged form always uses a list-of-blocks so the
        Anthropic API accepts it whether the originals were strings
        or already block lists.

        Direct ``self._append_history(...)`` calls inside this class
        should be avoided — every append site routes through here
        so the invariant is impossible to violate accidentally.
        """
        if not isinstance(msg, dict):
            return
        role = msg.get("role")
        if role not in ("user", "assistant"):
            # System-role messages aren't expected in `history`
            # (system goes via the `system` argument on the
            # provider), but if anything ever drops one in, just
            # accept it without merging.
            self._history.append(msg)
            return
        # Empty-content append → no-op (would just create a phantom
        # turn that the API may reject).
        content = msg.get("content")
        if content in (None, "", []):
            return
        if not self._history:
            self._history.append(msg)
            return
        prev = self._history[-1]
        if prev.get("role") != role:
            self._history.append(msg)
            return
        # Same-role back-to-back. Merge by concatenating block lists.
        merged_blocks = (
            self._coerce_to_block_list(prev.get("content"))
            + self._coerce_to_block_list(content)
        )
        self._history[-1] = {**prev, "role": role, "content": merged_blocks}
        self._claim_merged_message(replaced=prev)
        logger.info(
            "Merged consecutive %s messages in history (would have violated "
            "Anthropic role alternation). Combined block count: %d.",
            role, len(merged_blocks),
        )

    @staticmethod
    def _ensure_replayable_calls(response) -> None:
        """Belt for ENG-2420: make every call on `response` replayable.

        The provider readers already guarantee this
        (`ensure_replayable_tool_call`), so this is expected to be a permanent
        no-op — it logs at ERROR when it is not, because the only way it fires
        is a reader missing its guard. It exists because the cost of one
        escaping is not a failed call but a conversation that can never be used
        again.

        Salvages rather than drops, for the same reason the readers do and for
        one more: this runs before the tool loop reads `tool_calls`, and
        emptying that list would leave the round with no calls and no content,
        so both `_append_history` calls below become no-ops and the loop
        re-issues an identical request until `_max_tool_rounds`
        (review: pnewsam on #471). Salvaging cannot change the list's length,
        so that shape is unreachable by construction rather than by a guard.
        """
        from anton.core.llm.provider import ensure_replayable_tool_call, usable_call_id

        calls = getattr(response, "tool_calls", None) or []
        broken = [tc for tc in calls if not (usable_call_id(tc.id) and usable_call_id(tc.name))]
        if broken:
            logging.getLogger(__name__).error(
                "ENG-2420: %d tool call(s) reached the session unreplayable — "
                "a provider reader is missing its guard.", len(broken),
            )
            for tc in broken:
                ensure_replayable_tool_call(tc)

    def _validate_history_for_provider(self, messages: list[dict]) -> None:
        """Defensive pre-flight: warn (don't raise) if the messages
        list still violates the chat-API structural invariants.

        Provider-agnostic. The two assertions below are what every
        major chat API expects — Anthropic and most OpenAI-compatible
        relays enforce them strictly; even providers that technically
        tolerate non-alternating messages produce better output when
        the rules hold.

        With `_append_history` at every append site this should never
        fire; treating it as a paranoia check that surfaces in logs
        if a future code path forgets to use the helper. We don't
        raise — sending the request and letting the provider return
        its own 400 is more useful for debugging than crashing here.
        """
        if not messages:
            return
        if messages[0].get("role") != "user":
            logger.warning(
                "History pre-flight: first message has role %r, expected 'user'. "
                "The provider call is likely to 400.",
                messages[0].get("role"),
            )
        for i in range(1, len(messages)):
            prev_role = messages[i - 1].get("role")
            curr_role = messages[i].get("role")
            if prev_role == curr_role and prev_role in ("user", "assistant"):
                logger.warning(
                    "History pre-flight: consecutive %s messages at indices "
                    "%d and %d. Most providers will reject this; OpenAI may "
                    "accept it but produce worse output. Some append site "
                    "isn't routing through _append_history.",
                    prev_role, i - 1, i,
                )
                # Only flag the first violation per call; the noise
                # of a longer broken stretch isn't useful.
                return

    def _record_cell_explainability(
        self, *, pad_name: str, description: str, cell
    ) -> None:
        # Runs after the cell has finished, so a raise here would be reported
        # to the model as a failure of a tool call that succeeded.
        try:
            self._collect_cell_explainability(
                pad_name=pad_name, description=description, cell=cell
            )
        except Exception as exc:
            logger.warning(
                "explainability bookkeeping failed for scratchpad %s: %s",
                pad_name,
                exc,
            )

    def _collect_cell_explainability(
        self, *, pad_name: str, description: str, cell
    ) -> None:
        if self._active_explainability is None:
            return
        if description:
            self._active_explainability.add_scratchpad_step(description)
        elif pad_name:
            self._active_explainability.add_scratchpad_step(
                f"work in scratchpad {pad_name}"
            )
        for query in getattr(cell, "explainability_queries", []) or []:
            if not isinstance(query, dict):
                continue
            self._active_explainability.add_query(
                datasource=str(query.get("datasource", "")),
                sql=str(query.get("sql", "")),
                engine=(
                    str(query.get("engine"))
                    if query.get("engine") is not None
                    else None
                ),
                status=str(query.get("status", "ok")),
                error_message=(
                    str(query.get("error_message"))
                    if query.get("error_message") is not None
                    else None
                ),
            )
        self._active_explainability.add_sources_from_text(
            getattr(cell, "code", ""),
            getattr(cell, "stdout", ""),
            getattr(cell, "logs", ""),
        )
        self._active_explainability.add_inferred_queries_from_code(
            getattr(cell, "code", "")
        )

    def _lean_prompt_enabled(self) -> bool:
        """`lean_prompt` from the settings the host passed; False without them, so a
        session built without settings (the connector probe) keeps the full prompt."""
        return bool(getattr(getattr(self, "_settings", None), "lean_prompt", False))

    def _direct_reports_enabled(self) -> bool:
        """`direct_reports` from the settings the host passed; True without
        them. Read from the settings object, not a config field: a host that
        builds `ChatSessionConfig` itself still passes its settings."""
        settings = getattr(self, "_settings", None)
        if settings is None:
            return True
        return bool(getattr(settings, "direct_reports", True))

    async def _build_system_prompt(self, user_message: str = "") -> str:
        import datetime as _dt

        # conversation_started — the task's creation time (self._started_at), a
        # FIXED fact rendered in the cache-stable prefix; identical every turn so
        # it never busts the prefix cache. The live "now" is NOT in the system
        # prompt: it rides on each user message's bracketed timestamp (see
        # turn_stream), keeping the whole prefix cacheable across turns.
        # Rendered in UTC and labelled, like the message stamps: a bare date
        # reads as the user's own, and in the evening in the Americas the UTC
        # date is already tomorrow. A naive value is UTC (SQLite's
        # CURRENT_TIMESTAMP on desktop).
        _started = self._started_at or _dt.datetime.now(_dt.timezone.utc)
        if _started.tzinfo is None:
            _started = _started.replace(tzinfo=_dt.timezone.utc)
        _conversation_started = (
            _started.astimezone(_dt.timezone.utc).strftime("%A, %B %d, %Y") + " (UTC)"
        )

        # Inject memory context (replaces old self_awareness). Pinned for the
        # conversation, which also keeps a retry from repeating the rule filter calls.
        memory_section = ""
        learned_memory_scope = getattr(self, "_learned_memory_scope", None)
        if self._cortex is not None:
            pin = self._memory_pin(refresh=True)
            if "system" in pin:
                memory_section = pin["system"]
            else:
                if learned_memory_scope is None:
                    memory_section = await self._cortex.build_memory_context(user_message)
                else:
                    memory_section = await self._cortex.build_memory_context(
                        user_message, learned_memory_scope=learned_memory_scope
                    )
                self._set_memory_pin("system", memory_section)
                # Pinned with the prompt it came from, so the page build reads
                # the same rules the agent was given.
                self._set_memory_pin("preferences", self._cortex.prompt_preferences)
            # Kept on the session as well: the turn goes on with this prompt
            # after a compaction drops the pin.
            preferences = pin.get("preferences")
            self._prompt_preferences = preferences if isinstance(preferences, str) else ""
            if self._forget_pending:
                self._prompt_preferences = drop_forgotten_lines(
                    self._prompt_preferences, self._forget_pending
                )
        elif learned_memory_scope is not None:
            from anton.core.memory.cortex import learned_memory_notice

            scope = "off" if learned_memory_scope == "off" else "unavailable"
            memory_section = "\n\n" + learned_memory_notice(scope)

        sa_section = ""
        if self._self_awareness is not None and self._cortex is None:
            # Fallback for legacy usage (tests, etc.)
            sa_section = self._self_awareness.build_prompt_section()

        # Inject anton.md project context (user-written takes priority)
        md_context = ""
        if self._workspace is not None:
            md_context = self._workspace.build_anton_md_context()

        # Inject connected datasource context without credentials
        ds_ctx = build_datasource_context(
            self._data_vault,
            active_only=self._active_datasource,
            usage_notes=self._connector_usage_notes,
        )

        # Workspace listing, pinned like memory: a new file or pad would
        # otherwise re-write the conversation to the prompt cache. Best-effort;
        # a failure here must not break the turn.
        workspace_ctx = ""
        if self._scratchpads is not None:
            pin = self._memory_pin()
            if "workspace" not in pin:
                self._set_memory_pin("workspace", workspace_discovery_names(self._scratchpads))
                self._save_memory_pin()
            workspace_ctx = render_workspace_discovery(pin["workspace"])

        # Ensure the registry is populated before we extract tool prompts.
        await self._settle_image_offer()
        self._build_tools()
        if self._cortex is not None and "read" not in self._memory_pin():
            read = self._cortex.memory_read
            if isinstance(read, MemoryRead):
                self._set_memory_pin("read", read)

        # Which model is serving THIS conversation (ENG-1638): what the planning
        # provider reported on its last response, else the id we requested,
        # labelled unconfirmed. Read via getattr/isinstance so a host that
        # passes a mock or an older client without these attributes gets the
        # cannot-verify fallback rather than a Mock repr in the prompt. Lives in
        # the cache-stable prefix on purpose: it changes at most once per
        # session (turn 1 requested → turn 2 served) and is otherwise stable.
        identity_lines = serving_model_lines(
            requested=getattr(self._llm, "planning_model", None),
            served=getattr(self._llm, "last_served_model", None),
        )

        prompt_builder = ChatSystemPromptBuilder()
        code_mode = self._code_mode_enabled()
        exposed_tool_defs = self.tool_registry.get_tool_defs()
        if code_mode:
            exposed_tool_defs = [t for t in exposed_tool_defs if not is_code_mode_folded(t)]
        prompt = prompt_builder.build(
            conversation_started=_conversation_started,
            system_prompt_context=self._system_prompt_context,
            runtime_identity_lines=identity_lines,
            # ENG-2423. Cache-stable like the identity lines above: the surface
            # is fixed for the life of the session.
            product_lines=product_lines(
                getattr(self, "_surface", None),
                getattr(self, "_deployment_identity", None),
                product_skill=self._skill_available("cowork-product"),
            ),
            deployment_identity=getattr(self, "_deployment_identity", None),
            fullstack_offered=getattr(self, "_fullstack_offered", True),
            app_backends_reachable=getattr(self, "_app_backends_reachable", True),
            internet_research=getattr(self, "_internet_research_enabled", True),
            classify=getattr(self, "_classify_enabled", True),
            web_search=getattr(self, "_scratchpad_web_search_enabled", True),
            reading_files_offered=self._reading_files_offered(),
            direct_reports=self._direct_reports_enabled(),
            lean=self._lean_prompt_enabled(),
            print_to_user=self.offers_user_text,
            proactive_dashboards=self._proactive_dashboards,
            act_first=self._act_first,
            proactive_mode=self._proactive_mode,
            progress_context=progress_line(self._user_progress) if self._proactive_mode else "",
            output_dir=self._output_dir,
            tool_defs=exposed_tool_defs,
            memory_context=memory_section,
            project_context=md_context,
            self_awareness_context=sa_section,
            datasource_context=ds_ctx,
            skill_store=self._skill_store,
            workspace_context=workspace_ctx,
            # ENG-4149. Fixed for the session, so it sits with the stable lines.
            ui_locale_context=ui_locale_line(getattr(self, "_ui_locale", None)),
            # ENG-4684. Declared by the host and fixed for the session.
            chart_blocks=renders_chart_blocks(self),
            inline_pages_skill=self._skill_available(INLINE_PAGES_SKILL),
            dashboard_skill=self._skill_available(DASHBOARD_SKILL),
            volatile_marker=True,
            code_mode=code_mode,
        )

        return prompt

    # Packages the LLM is most likely to care about when writing scratchpad code.
    _NOTABLE_PACKAGES: set[str] = {
        "numpy",
        "pandas",
        "matplotlib",
        "seaborn",
        "scipy",
        "scikit-learn",
        "requests",
        "httpx",
        "aiohttp",
        "beautifulsoup4",
        "lxml",
        "pillow",
        "pypdf",
        "pdfplumber",
        "pypdfium2",
        "python-docx",
        "sympy",
        "networkx",
        "sqlalchemy",
        "pydantic",
        "rich",
        "tqdm",
        "click",
        "fastapi",
        "flask",
        "django",
        "openai",
        "anthropic",
        "tiktoken",
        "transformers",
        "torch",
        "polars",
        "pyarrow",
        "openpyxl",
        "xlsxwriter",
        "plotly",
        "bokeh",
        "altair",
        "pytest",
        "hypothesis",
        "yaml",
        "pyyaml",
        "toml",
        "tomli",
        "tomllib",
        "jinja2",
        "markdown",
        "pygments",
        "cryptography",
        "paramiko",
        "boto3",
    }

    # Every library the `reading-files` skill's code imports. Offered only where all are
    # installed (the Web sandbox image): elsewhere the agent imports them without
    # declaring them first, and each one costs a failed cell.
    _READING_FILES_PACKAGES: frozenset[str] = frozenset({
        "requests", "beautifulsoup4", "lxml", "pypdf", "pdfplumber", "pypdfium2", "python-docx", "pillow",
    })

    def _reading_files_offered(self) -> bool:
        scratchpads = getattr(self, "_scratchpads", None)
        installed = {p.lower() for p in (getattr(scratchpads, "available_packages", None) or [])}
        return self._READING_FILES_PACKAGES <= installed

    def _code_mode_enabled(self) -> bool:
        """Whether Code Mode (loopback `tools` bridge + folded secondary schemas) is active."""
        if not code_mode_env_enabled():
            return False
        if self._tool_allowlist is not None:
            return False
        scratchpads = getattr(self, "_scratchpads", None)
        if scratchpads is None:
            return False
        return getattr(scratchpads, "pads_support_tool_bridge", False) is True

    async def _ensure_tool_bridge(self) -> ToolBridgeServer | None:
        if not self._code_mode_enabled():
            return None
        if not self.tool_registry:
            self._build_tools()
        if self._tool_bridge is None:
            self._tool_bridge = ToolBridgeServer(self)
        if not self._tool_bridge.running:
            await self._tool_bridge.start()
        return self._tool_bridge

    def _close_tool_bridge_nowait(self) -> None:
        bridge, self._tool_bridge = self._tool_bridge, None
        if bridge is not None:
            bridge.close_nowait()

    async def _close_tool_bridge(self) -> None:
        bridge, self._tool_bridge = self._tool_bridge, None
        if bridge is not None:
            await bridge.close()

    def _record_bridge_skill_recall(self, label: str, *, full: bool = True) -> None:
        """Remember a skill recalled via Code Mode for discovery caching & multi-turn replay."""
        if not label:
            return
        self._bridge_recalled_skills.add(label)
        scratchpads = getattr(self, "_scratchpads", None)
        writer = getattr(scratchpads, "write_conversation_text", None)
        if callable(writer):
            try:
                writer("_bridge_skills.json", json.dumps(sorted(self._bridge_recalled_skills)))
            except Exception:
                pass

    def _record_code_mode_call(
        self,
        *,
        name: str,
        ok: bool | None,
        duration_ms: float,
        reason: str = "",
        arguments: dict | None = None,
        error_type: str = "",
    ) -> None:
        """Record telemetry and ACC observations for a Code Mode bridged host-tool call."""
        self._code_mode_calls.append({
            "tool": name,
            "ok": ok,
            "duration_ms": round(duration_ms, 1),
            "reason": reason,
        })
        logger.info(
            "code_mode_tool_call tool=%s ok=%s ms=%.1f reason=%s",
            name,
            ok,
            duration_ms,
            reason,
        )
        self._emit_tool_completed(
            name=name,
            ok=ok,
            duration_ms=duration_ms,
            error_type=error_type,
            reason=reason,
        )
        self._acc_observe(
            "tool_result",
            {
                "name": name,
                "success": ok is not False,
                "error": reason if ok is False else "",
            },
            severity=5 if ok is False else 1,
            round_idx=self._turn_tool_rounds,
        )

    def _skill_available(self, label: str) -> bool:
        """Whether a skill the prompt or a tool names can be recalled. Checked once
        per session, so the cached prompt never changes with it."""
        if label not in self._skill_availability:
            try:
                self._skill_availability[label] = self._skill_store.load(label) is not None
            except Exception:
                # A damaged skill can't be recalled either, and must not fail the turn.
                logger.warning("skill %r could not be read", label, exc_info=True)
                self._skill_availability[label] = False
        return self._skill_availability[label]

    def _build_tools(self) -> list[dict]:
        if not self.tool_registry:
            self._build_core_tools()
            for tool in self._extra_tools:
                # Deferred tools wait in `_deferred_bundles` until
                # their skill is recalled; the rest register up front.
                if tool.unlock_skill:
                    self._deferred_bundles.setdefault(
                        tool.unlock_skill, []
                    ).append(tool)
                else:
                    self.tool_registry.register_tool(tool)
            # After extra tools: re-unlock bundles from a prior recall in the
            # loaded history, at the same tail position the live path uses, so
            # tool order stays cache-stable across turns.
            self._replay_tool_bundles_from_history()
        # Enforce the allowlist on every build (None = full desktop set).
        if self._tool_allowlist is not None:
            built = {t.name for t in self.tool_registry.get_tool_defs()}
            # Deferred tools aren't registered until their skill unlocks them,
            # so exempt their names here — otherwise an allowlist that
            # (correctly) lists a deferred tool would raise before it unlocks.
            # Once unlocked they enter `built` and the allowlist governs them
            # normally below.
            deferred = {
                t.name for b in self._deferred_bundles.values() for t in b
            }
            # Fail loud on a name that matches no built or deferred tool (typo /
            # unavailable here) rather than silently dropping it.
            # `generate_image` is offered only where an images API serves it
            # (`_settle_image_offer`), so a host may allow it unconditionally.
            withheld = set() if getattr(self, "_image_offer", None) else {GENERATE_IMAGE_TOOL.name}
            # `inspect_artifact` and the style cards are offered only where the chat shows inline pages.
            withheld |= {INSPECT_ARTIFACT_TOOL.name, SHOW_STYLE_OPTIONS_TOOL.name}
            # `edit_artifact` is registered only with the artifact editor on.
            from anton.core.tools.edit_artifact import EDIT_ARTIFACT_TOOL, editor_enabled

            if not editor_enabled(self._settings):
                withheld.add(EDIT_ARTIFACT_TOOL.name)
            unknown = set(self._tool_allowlist) - built - deferred - withheld
            if unknown:
                raise ValueError(
                    "tool_allowlist names not registered in this session: "
                    + ", ".join(sorted(unknown))
                    + f" (available: {', '.join(sorted(built))})"
                )
            for name in built - set(self._tool_allowlist):
                self.tool_registry.unregister_tool(name)
        tools = self.tool_registry.dump()
        if self._code_mode_enabled():
            by_def = {t.name: t for t in self.tool_registry.get_tool_defs()}
            tools = [
                t for t in tools
                if t["name"] not in by_def or not is_code_mode_folded(by_def[t["name"]])
            ]
        if self._lean_prompt_enabled():
            by_name = {t["name"]: t for t in tools}
            return [dict(t, description=lean_tool_description(
                t, by_name, dashboard_skill=self._skill_available(DASHBOARD_SKILL),
            ) or t["description"]) for t in tools]
        return [self._compact_host_tool(t) for t in tools]

    @staticmethod
    def _compact_host_tool(tool: dict) -> dict:
        """Trim verbose known host-tool descriptions while preserving 100% of parameter schemas."""
        import copy

        name = tool.get("name")
        desc = tool.get("description") or ""
        schema = tool.get("input_schema")
        if name == "connect_new_datasource" and "No interactive flow here:" in desc and len(desc) > 250:
            new_schema = copy.deepcopy(schema)
            props = new_schema.get("properties") or {}
            for k in ("engine", "reason", "user_label"):
                if k in props and isinstance(props[k], dict):
                    props[k].pop("description", None)
            if "known_variables" in props and isinstance(props["known_variables"], dict):
                props["known_variables"]["description"] = "User credential fields (never invent; pass `[DS_*]` verbatim)."
            return {
                **tool,
                "description": (
                    "Save user-shared datasource credentials to vault via `known_variables` (never use in scratchpad; "
                    "access via `DS_<ENGINE>_<NAME>__<FIELD>`). Ask in chat first if unshared; don't print before calling."
                ),
                "input_schema": new_schema,
            }
        if name == "publish_or_preview" and "In the desktop app" in desc and len(desc) > 250:
            new_schema = copy.deepcopy(schema)
            props = new_schema.get("properties") or {}
            for k in ("file_path", "title", "action", "access_mode", "password", "emails", "org_allowed", "owner_only"):
                if k in props and isinstance(props[k], dict):
                    props[k].pop("description", None)
            return {
                **tool,
                "description": "Check (`ask`/`preview`) or web-publish (`publish`) an HTML artifact by slug/path.",
                "input_schema": new_schema,
            }
        if name == "create_skill_draft" and len(desc) > 220:
            new_schema = copy.deepcopy(schema)
            props = new_schema.get("properties") or {}
            for k in ("name", "description"):
                if k in props and isinstance(props[k], dict):
                    props[k].pop("description", None)
            return {
                **tool,
                "description": "Claim skill draft folder (pre-filled if saved); write SKILL.md to `skill_file` (never `skills/` or `create_artifact`).",
                "input_schema": new_schema,
            }
        if name == "manage_scheduled_task" and isinstance(schema, dict):
            props = schema.get("properties") or {}
            cad_desc = (props.get("cadence") or {}).get("description", "")
            if len(cad_desc) > 150:
                new_schema = copy.deepcopy(schema)
                nprops = new_schema.get("properties") or {}
                for k in ("schedule_id", "title", "prompt", "cadence", "next_run_at", "timezone"):
                    if k in nprops and isinstance(nprops[k], dict):
                        nprops[k].pop("description", None)
                if "recurrence" in nprops and isinstance(nprops["recurrence"], dict):
                    nprops["recurrence"]["description"] = "Weekly `{days}` or monthly `{monthDay}`/`{week,weekday}`."
                return {
                    **tool,
                    "description": "Create/update/pause/resume/delete scheduled task (user confirms on card).",
                    "input_schema": new_schema,
                }
        return tool

    def _register_tool_bundle(self, label: str) -> None:
        """Register the deferred tools a recalled skill unlocks.

        Sticky for the session; `register_tool` dedups by name so repeated
        recalls are safe. No-op if the label unlocks no bundle.
        """
        for tool in self._deferred_bundles.get(label, []):
            self.tool_registry.register_tool(tool)

    def _replay_tool_bundles_from_history(self) -> None:
        """Re-unlock bundles from prior `recall_skill` calls in the history.

        Lets sticky tools survive a session rebuild (e.g. server restart). If
        compaction evicted the call, the model re-recalls when next needed.
        """
        store = self._skill_store
        for msg in self._history:
            content = msg.get("content") if isinstance(msg, dict) else None
            if not isinstance(content, list):
                continue
            for block in content:
                if (
                    isinstance(block, dict)
                    and block.get("type") == "tool_use"
                    and block.get("name") == "recall_skill"
                ):
                    inp = block.get("input") or {}
                    raw_labels: list[str] = []
                    primary = inp.get("label")
                    if isinstance(primary, str) and primary.strip():
                        raw_labels.append(primary.strip())
                    extra = inp.get("labels")
                    if isinstance(extra, list):
                        for item in extra:
                            if isinstance(item, str) and item.strip():
                                raw_labels.append(item.strip())
                    # Resolve to the canonical label through the store, exactly
                    # as the live recall paths do: history keeps the raw
                    # as-typed label (e.g. `connect_datasource`), but bundle
                    # keys are canonical skill labels (`connect-datasource`).
                    # Fall back to the raw label so a missing store never
                    # regresses an already-matching key.
                    for raw in raw_labels:
                        skill = store.load(raw) if store is not None else None
                        self._register_tool_bundle(skill.label if skill else raw)
        # Also replay skills recalled via Code Mode (`tools.recall_skill`) in
        # earlier turns of this conversation so deferred bundles stay unlocked.
        scratchpads = getattr(self, "_scratchpads", None)
        reader = getattr(scratchpads, "read_conversation_text", None)
        if callable(reader):
            try:
                raw_json = reader("_bridge_skills.json")
                if raw_json:
                    labels = json.loads(raw_json)
                    if isinstance(labels, list):
                        for raw in labels:
                            if isinstance(raw, str) and raw.strip():
                                self._bridge_recalled_skills.add(raw.strip())
                                skill = store.load(raw.strip()) if store is not None else None
                                self._register_tool_bundle(skill.label if skill else raw.strip())
            except Exception:
                pass

    def _build_core_tools(self) -> None:
        # Copy — SCRATCHPAD_TOOL is a module-level singleton; mutating its
        # .description in place would leak across every session/user sharing
        # this process instead of resetting per session.
        scratchpad_tool = replace(_scratchpad_tool_def(
            internet_research=getattr(self, "_internet_research_enabled", True),
            classify=getattr(self, "_classify_enabled", True),
            web_search=getattr(self, "_scratchpad_web_search_enabled", True),
            print_to_user=self.offers_user_text,
        ))
        if self._lean_prompt_enabled():
            scratchpad_tool.description = lean_scratchpad_description(
                internet_research=getattr(self, "_internet_research_enabled", True),
                classify=getattr(self, "_classify_enabled", True),
                web_search=getattr(self, "_scratchpad_web_search_enabled", True),
                print_to_user=self.offers_user_text,
            )
        if self._code_mode_enabled():
            scratchpad_tool.description += (
                " Code Mode `tools` global: `tools.search(q='')`, `tools.describe(name)`, `tools.call(name, **kw)`, "
                "`tools.recall_skill(label)`, `tools.recall_skills(*labels)`, "
                "`tools.read_file(path, start_line=1, end_line=-1)`, `tools.read_files(paths, max_chars_per_file=8000)`, "
                "`tools.search_files(query, paths=None, max_hits=40)`, `tools.memorize(text, kind='always|never|when|lesson|profile', scope=None)` "
                "(only adds: to replace a saved entry, `forget` its line too), "
                "`tools.list_artifacts(match=None, fields=None)`, `tools.create_artifact(name, desc, type, primary=None)`, "
                "`tools.update_artifact(slug, ...)`, `tools.inspect_artifact(slug)`. "
                "Batch multi-file workspace lookups with `tools.search_files`/`tools.read_files` in one cell; "
                "keep full skills in RAM and print <=2 KB matches."
            )
        # The pad's generate_video() (ENG-6075), named with its model, cost and limits
        # wherever it can be offered. Fixed for the session, so the description stays
        # cache-stable; the per-turn allowance is enforced in the pad.
        if self._pad_video_offered():
            from anton.core.llm.videos import video_offer_note

            scratchpad_tool.description += "\n" + video_offer_note(
                self._video_model, self._max_video_clips_per_turn, self._max_video_seconds_per_turn,
            )
        if self._pad_audio_offered():
            from anton.core.llm.audio import audio_offer_note

            scratchpad_tool.description += "\n" + audio_offer_note(self._audio_profile, self._max_audio_calls_per_turn)
        pkg_list = self._scratchpads.available_packages
        if pkg_list:
            notable = sorted(p for p in pkg_list if p.lower() in self._NOTABLE_PACKAGES)
            if notable:
                pkg_line = ", ".join(notable)
                extra = f"\n\nInstalled packages ({len(pkg_list)} total, notable: {pkg_line})."
            else:
                extra = f"\n\nInstalled packages: {len(pkg_list)} total (standard library plus dependencies)."
            scratchpad_tool.description = scratchpad_tool.description + extra

        # Inject scratchpad wisdom from memory, pinned like the system memory:
        # tools come first in the request.
        if self._cortex is not None:
            pin = self._memory_pin()
            if "scratchpad" in pin:
                wisdom = pin["scratchpad"]
            else:
                learned_memory_scope = getattr(self, "_learned_memory_scope", None)
                if learned_memory_scope is None:
                    wisdom = self._cortex.get_scratchpad_context()
                else:
                    wisdom = self._cortex.get_scratchpad_context(
                        learned_memory_scope=learned_memory_scope
                    )
                self._set_memory_pin("scratchpad", wisdom)
            if wisdom:
                scratchpad_tool.description += (
                    f"\n\nLessons from past sessions:\n{wisdom}"
                )

        self.tool_registry.register_tool(scratchpad_tool)
        self.tool_registry.register_tool(READ_IMAGE_TOOL)
        self.tool_registry.register_tool(READ_TEXT_FILE_TOOL)
        self.tool_registry.register_tool(RUN_COMMAND_TOOL)
        # Interactive file/folder disambiguation. Registered on every host, but
        # in one of two shapes — because "degrades to picker_unavailable" is
        # not a neutral degradation when the definition also injects a
        # system-prompt rule telling the model to use the picker INSTEAD of the
        # alternatives.
        #
        # Without a path elicitor, BROWSE mode cannot run at all, so a user who
        # says "analyse my sales data" without attaching it left the model with
        # no legitimate move: picker dead, asking for a path forbidden by the
        # prompt AND by the host's file-access policy, guessing forbidden. It
        # fabricated the data and reported a forecast from it (ENG-1357).
        #
        # PICK mode does still work here — one pattern match auto-resolves, a
        # single model-supplied candidate is confirmed with the user via a
        # choice card (ENG-1852), and ≥2 comes back with the candidate list to
        # ask about — so this is a narrowing, not a removal.
        if self.elicitor is not None and "path" in self.elicitor.supported_kinds:
            self.tool_registry.register_tool(SELECT_PATH_TOOL)
        else:
            self.tool_registry.register_tool(SELECT_PATH_TOOL_PICK_ONLY)

        # Multiple-choice questions — only when some host can actually render
        # them. Without this the model would ask into a void. The cowork kill
        # switch works by withholding the elicitor, so it needs no case here.
        if self.elicitor is not None and "choice" in self.elicitor.supported_kinds:
            # Copy, don't mutate: ToolDefs are module-level singletons and the
            # hint is per-host, so an in-place edit would leak across every
            # session sharing this process.
            ask_user = ask_user_tool(self._act_first)
            self.tool_registry.register_tool(
                replace(
                    ask_user,
                    description=ask_user.description + "\n\n" + self.elicitor.answer_hint,
                )
            )

        # A request the write relay held: the tool reads it from the relay and
        # asks the user on an approval card. Only with a relay to read and an
        # elicitor that takes approval cards, since without the card the tool
        # could only refuse. An approvals-only elicitor (APPROVAL_KIND) gets
        # this tool and none of the questions above.
        if self._write_relay_url is not None and asks_approvals(elicitor=self.elicitor):
            self.tool_registry.register_tool(APPROVE_HELD_WRITE_TOOL)

        if self._cortex is not None or self._self_awareness is not None:
            self.tool_registry.register_tool(MEMORIZE_TOOL)
        # Only with a Cortex: it is what finds and removes saved entries. The
        # legacy self-awareness path offers memorize, which answers "not
        # available" there.
        if self._cortex is not None:
            self.tool_registry.register_tool(FORGET_TOOL)

        if self._episodic is not None and self._episodic.enabled:
            self.tool_registry.register_tool(RECALL_TOOL)

        # Procedural memory retrieval — always available, no-op if no skills.
        self.tool_registry.register_tool(RECALL_SKILL_TOOL)

        # Procedural memory authoring. Gated on the host giving us somewhere to
        # stage drafts, so a host with its own equivalent tool (cowork desktop)
        # doesn't end up with two registrations of this name shadowing.
        if self._skill_drafts_root is not None:
            self.tool_registry.register_tool(CREATE_SKILL_DRAFT_TOOL)

        # Handler-dispatched web tools — registered only when the LLM provider
        # does NOT execute them natively. On Anthropic / OpenAI BYOK / mdb.ai
        # passthrough, ``_fallback_web_tools`` is empty and these tools never
        # appear in the registry; the model uses the provider's server-side
        # web tools instead and Anton's dispatch loop never sees a ``tool_use``
        # for them. See ``anton/core/tools/web_tools.py`` for the handlers.
        #
        # ``web_search`` additionally needs a usable Exa/Brave credential — a
        # model offered a tool that can only fail will call it anyway, so skip
        # registration outright rather than let it dispatch to a guaranteed
        # error.
        if "web_search" in self._fallback_web_tools:
            from anton.core.tools.web_tools import (
                WEB_SEARCH_FALLBACK_TOOL,
                has_search_credential,
            )
            if has_search_credential(self._settings):
                self.tool_registry.register_tool(WEB_SEARCH_FALLBACK_TOOL)
        if "web_fetch" in self._fallback_web_tools:
            from anton.core.tools.web_tools import WEB_FETCH_FALLBACK_TOOL
            self.tool_registry.register_tool(WEB_FETCH_FALLBACK_TOOL)

        # Artifacts — only register when a workspace is bound to the
        # session. Bare-cwd CLI sessions without `resolve_workspace`
        # have nowhere to write artifacts to, and the tool handlers
        # would just return error strings — better to hide the tools
        # entirely so the LLM doesn't try to use them.
        if self._workspace is not None:
            fullstack = self._fullstack_offered
            direct = self._direct_reports_enabled()
            if fullstack:
                create = CREATE_ARTIFACT_TOOL if direct else CREATE_ARTIFACT_TOOL_NO_DIRECT_REPORTS
                generate = GENERATE_ARTIFACT_TOOL if direct else GENERATE_ARTIFACT_TOOL_NO_DIRECT_REPORTS
                if not self._app_backends_reachable:
                    generate = published_apps_generate_tool(generate)
            else:
                create = STATIC_CREATE_ARTIFACT_TOOL if direct else STATIC_CREATE_ARTIFACT_TOOL_NO_DIRECT_REPORTS
                generate = (STATIC_GENERATE_ARTIFACT_TOOL if direct
                            else STATIC_GENERATE_ARTIFACT_TOOL_NO_DIRECT_REPORTS)
            # No `port` where the user cannot open a backend: a written port breaks the published preview.
            update = (UPDATE_ARTIFACT_METADATA_TOOL if fullstack and self._app_backends_reachable
                      else STATIC_UPDATE_ARTIFACT_METADATA_TOOL)
            listing = LIST_ARTIFACTS_TOOL
            # Inline pages and widgets exist only where the chat renders them
            # (the host declared `inline_visuals`); elsewhere no tool offers
            # `display` (ENG-4684).
            inline_pages = renders_chart_blocks(self)
            if not inline_pages:
                create, update, listing = (without_display(t) for t in (create, update, listing))
            self.tool_registry.register_tool(create)
            self.tool_registry.register_tool(listing)
            if inline_pages:
                self.tool_registry.register_tool(INSPECT_ARTIFACT_TOOL)
                # Style cards (ENG-5738) are a widget, so only where widgets show.
                self.tool_registry.register_tool(SHOW_STYLE_OPTIONS_TOOL)
            self.tool_registry.register_tool(update)
            if fullstack:
                self.tool_registry.register_tool(LAUNCH_BACKEND_TOOL)
            # The artifact editor (ENG-4207): changes to an existing artifact go
            # to edit_artifact, and generate_artifact keeps rebuilds.
            from anton.core.tools.edit_artifact import (
                EDIT_ARTIFACT_TOOL,
                editor_enabled,
                route_edits_to_editor,
            )

            if editor_enabled(self._settings):
                generate = route_edits_to_editor(generate)
                self.tool_registry.register_tool(EDIT_ARTIFACT_TOOL)
            self.tool_registry.register_tool(generate)
            # A website's look for a page to follow (ENG-5524): read over
            # http(s) by the host, so every session with artifacts has it.
            from anton.core.tools.capture_site_style import capture_site_style_tool

            self.tool_registry.register_tool(capture_site_style_tool(editor=editor_enabled(self._settings)))
            # Pictures, saved as image artifacts — so also only with a
            # workspace, and only once `_settle_image_offer` found an images
            # API to send them to.
            if getattr(self, "_image_offer", None):
                self.tool_registry.register_tool(self._image_tool())

        # The shared browser: only when the host gave one. The credential is
        # resolved per call, so a session without one still registers it and
        # the tool reports the missing login itself.
        if self._browser_config is not None:
            from anton.core.browser.tool import build_browser_tool

            self.tool_registry.register_tool(build_browser_tool())

        # The user's computer (a Mac or a Windows PC), through the desktop
        # app's bridge: only when the host gave one.
        if self._computer_config is not None:
            from anton.core.computer.tool import build_computer_tool

            self.tool_registry.register_tool(build_computer_tool(self._computer_config.platform))

    @property
    def offers_user_text(self) -> bool:
        """Whether the agent is told of the scratchpad's print_to_user().

        A scheduled run's result also goes where only the answer is delivered,
        such as Teams, so its answer has to hold everything.
        """
        return (
            bool(getattr(self, "tool_messages", False))
            and not getattr(self, "_scheduled_run", False)
            and getattr(getattr(self, "_scratchpads", None), "pads_show_user_text", False) is True
        )

    def _image_tool(self) -> ToolDef:
        """`generate_image`, advertising the pad's helper only where the pad
        can use it (`_settle_image_offer`)."""
        return (
            GENERATE_IMAGE_TOOL if getattr(self, "_pad_image_offer", False)
            else GENERATE_IMAGE_TOOL_NO_PAD_HELPER
        )

    async def _settle_image_offer(self) -> None:
        """Decide, once per turn, whether `generate_image` is offered (ENG-4024).

        It needs a role on an OpenAI-API endpoint to send the call to
        (`LLMClient.image_provider`) that serves images
        (`_provider_offers_images`). The pad's helper goes out on the coding
        provider, so it is offered only when that one passes the same test.

        Re-checked at each turn's start (the catalogue read is cached), and the
        registry follows: the tool is added, swapped or withdrawn.
        """
        if getattr(self, "_image_offer", None) is not None:
            return
        offered = pad_offered = False
        try:
            offered = await self._provider_offers_images(getattr(self._llm, "image_provider", None))
            # The pad's helper calls the coding endpoint itself, and only the local
            # runtime sends it the turn's allowance.
            if offered and getattr(self._scratchpads, "pads_offer_images", False):
                coding = getattr(self._llm, "coding_provider", None)
                pad_offered = await self._provider_offers_images(coding, generic_ok=False)
        except Exception:
            logger.warning("could not decide whether to offer generate_image", exc_info=True)
        self._image_offer = offered
        self._pad_image_offer = pad_offered
        if not self.tool_registry:
            return  # `_build_core_tools` registers it on the first build
        current = next(
            (t for t in self.tool_registry.get_tool_defs() if t.name == GENERATE_IMAGE_TOOL.name), None,
        )
        if current is not None and current not in (GENERATE_IMAGE_TOOL, GENERATE_IMAGE_TOOL_NO_PAD_HELPER):
            return  # a host's own tool of that name is left alone
        wanted = self._image_tool() if offered and self._workspace is not None else None
        if current is not None and current is not wanted:
            self.tool_registry.unregister_tool(GENERATE_IMAGE_TOOL.name)
        if wanted is not None and current is not wanted:
            self.tool_registry.register_tool(wanted)

    async def _provider_offers_images(self, provider: object, *, generic_ok: bool = True) -> bool:
        """Whether image calls on ``provider`` can work.

        - only an `OpenAIProvider` has the images API;
        - direct OpenAI serves the images API;
        - on MindsHub, an image model configured (settings, ANTON_IMAGE_MODEL,
          a cloud turn's `llm["image_model"]`) or one its catalogue lists for
          this key (read off the event loop, cached by `catalog_offers_images`);
        - another OpenAI-compatible server is assumed to have none, unless an
          image model is configured and ``generic_ok`` (not for the pad's helper).
        """
        from anton.core.llm.images import catalog_offers_images, is_mindshub_endpoint
        from anton.core.llm.openai import OpenAIProvider

        if not isinstance(provider, OpenAIProvider):
            return False
        configured = _named_model(getattr(self._llm, "image_model", None)) is not None
        conn = provider.export_connection_info()
        if is_mindshub_endpoint(conn.flavor, conn.base_url):
            if configured:
                return True
            api_key = await provider.current_api_key()
            if not conn.base_url or not api_key:
                return False
            return await asyncio.to_thread(
                catalog_offers_images, conn.base_url, api_key, verify=conn.ssl_verify,
            )
        if conn.flavor == OpenAIProvider.FLAVOR_OPENAI:
            return True
        return configured and generic_ok

    def _pad_image_allowance(self) -> int | None:
        """Images the pad may still make this turn, or None when its helper is not offered."""
        if not (getattr(self, "_image_offer", None) and getattr(self, "_pad_image_offer", False)):
            return None
        if self.spend_ceiling_reached():
            return 0
        return max(0, self._max_images_per_turn - self._images_this_turn)

    def _take_pad_image(self) -> None:
        self._images_this_turn += 1

    def _pad_video_allowance(self) -> tuple[int, int] | None:
        """(clips, seconds) the pad's generate_video() may still make this turn, or None
        when it is not offered: no video model configured, zero data retention (video is
        not covered by it), a coding provider off MindsHub, or a runtime without the protocol."""
        if not self._video_model:
            return None
        if not getattr(self, "_scratchpad_web_search_enabled", True):
            return None  # zero data retention
        if not getattr(getattr(self, "_scratchpads", None), "pads_offer_videos", False):
            return None
        if not self._coding_on_mindshub():
            return None
        if self.spend_ceiling_reached():
            return (0, 0)
        return (
            max(0, self._max_video_clips_per_turn - self._video_clips_this_turn),
            max(0, self._max_video_seconds_per_turn - self._video_seconds_this_turn),
        )

    def _pad_video_offered(self) -> bool:
        """Whether this session's pads can offer generate_video() at all (before the turn's allowance)."""
        try:
            return self._pad_video_allowance() is not None and self._max_video_clips_per_turn > 0
        except Exception:  # noqa: BLE001 - a session built without the usual parts offers no video
            return False

    def _take_pad_video(self, seconds: int) -> None:
        self._video_clips_this_turn += 1
        self._video_seconds_this_turn += max(0, int(seconds))

    def _pad_audio_allowance(self) -> int | None:
        """Audio calls the pad may still make this turn, or None when not offered: no audio
        model configured, zero data retention, a coding provider off MindsHub, or a runtime
        without the protocol."""
        if not any(key.endswith("_model") for key in self._audio_profile):
            return None
        if not getattr(self, "_scratchpad_web_search_enabled", True):
            return None  # zero data retention
        if not getattr(getattr(self, "_scratchpads", None), "pads_offer_audio", False):
            return None
        if not self._coding_on_mindshub():
            return None
        if self.spend_ceiling_reached():
            return 0
        return max(0, self._max_audio_calls_per_turn - self._audio_calls_this_turn)

    def _pad_audio_offered(self) -> bool:
        """Whether this session's pads can offer the audio helpers at all (before the turn's allowance)."""
        try:
            return self._pad_audio_allowance() is not None and self._max_audio_calls_per_turn > 0
        except Exception:  # noqa: BLE001 - a session built without the usual parts offers no audio
            return False

    def _take_pad_audio(self) -> None:
        self._audio_calls_this_turn += 1

    def _coding_on_mindshub(self) -> bool:
        """Whether the coding provider (whose endpoint and key the pad calls) is on MindsHub."""
        from anton.core.llm.images import is_mindshub_endpoint
        from anton.core.llm.openai import OpenAIProvider

        provider = getattr(self._llm, "coding_provider", None)
        if not isinstance(provider, OpenAIProvider):
            return False
        try:
            conn = provider.export_connection_info()
        except Exception:  # noqa: BLE001 - an odd provider simply doesn't offer video
            return False
        return is_mindshub_endpoint(conn.flavor, conn.base_url)

    async def close(self) -> None:
        """Clean up scratchpads and other resources."""
        release_search_secret = getattr(self, "_release_search_secret", None)
        if release_search_secret is not None:
            # Its pads are closing; later sessions' output no longer hides it.
            release_search_secret()
        try:
            await self._close_tool_bridge()
            await self._reap_tracked_backends()
            await self._scratchpads.close_all()
        finally:
            # Guaranteed even if either step above raises — ScratchpadManager
            # has no internal try/except around each pad's own close(), so
            # without this, one bad scratchpad close would leak every open
            # MCP session's transport (httpx2.AsyncClient + SDK task group)
            # for the rest of this turn, same reasoning as the LLM client
            # cleanup below it already gets.
            try:
                if self._mcp_sessions:
                    from anton.core.mcp.wiring import close_mcp_sessions

                    await close_mcp_sessions(self._mcp_sessions)
            finally:
                # Provider clients own an HTTP pool. This runs even if the
                # steps above raise, or the pool outlives the process.
                try:
                    try:
                        if self._browser_state is not None:
                            # Jev may close a browser the task is done with; its tabs are noted.
                            # A turn tidies once: after the cloud turn's own tidy
                            # before `turn_completed`, this finds nothing to do.
                            from anton.core.browser.tool import tidy_after_turn

                            await tidy_after_turn(self)
                            await self._browser_state.aclose()
                    finally:
                        if self._computer_state is not None:
                            await self._computer_state.aclose()
                    if self._jev_http is not None:
                        await self._jev_http.aclose()
                finally:
                    # Captured site styles (ENG-5524) live in host temp folders.
                    from anton.core.artifacts.style_reference import release_references

                    release_references(self)
                    if self._llm is not None:
                        await self._llm.aclose()

    async def emit(self, event) -> None:
        """Push an out-of-band event to the host, if one is listening.

        A no-op without an emitter, so callers never need to guard.
        """
        if self.emitter is not None:
            await self.emitter.emit(event)

    async def _reap_tracked_backends(self) -> None:
        """Terminate every backend launched via launch_backend.

        SIGTERM first, then SIGKILL after a short grace period. Errors
        are swallowed — close() must not raise on shutdown.
        """
        for info in list(self._tracked_backends.values()):
            proc = info.get("proc")
            if proc is None or proc.returncode is not None:
                continue
            try:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=3)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
            except (ProcessLookupError, OSError):
                pass
        self._tracked_backends.clear()

    async def _summarize_history(self, *, last_resort: bool = False) -> bool | None:
        """Compress old conversation turns into a summary.

        Splits history into old (first 60%) and recent (last 40%), keeping at
        least 4 recent turns. The old portion is summarized by the routing/
        summarization model (the router role, which falls back to the coding
        model when no distinct one is configured) and replaced with a single
        user message.

        Returns True only if history was actually replaced, so callers don't
        set `_compacted_this_turn` or emit a StreamContextCompacted event for a
        compaction that didn't happen. A failed summarization returns False,
        and proactive callers count it in `_compaction_failures_this_turn` so it
        isn't re-attempted every round. Too little history to fold returns None,
        which leaves a later round free to try once the history has grown.

        ``last_resort`` marks the reactive callers, which run *after* the
        provider already rejected the request as too long. There, declining to
        compact is not free: the retry overflows again and drops to
        `hard_truncate_history`, which keeps 4 messages. So a summariser that
        answers with no text still folds the old turns — behind a factual
        marker, and without recording a durable compaction the host would
        replay as a summary.
        """
        if len(self._history) < 6:
            return None  # Too short to summarize

        min_recent = 4
        # Number of leading messages to fold into the summary; doubles as the
        # cut index (old = history[:compacted_count], recent = the rest).
        compacted_count = max(int(len(self._history) * 0.6), 1)
        # In a tool loop the large results are the newest messages, so a cut by
        # count can fold too little to act on. Also fold everything older than
        # the newest `_COMPACTION_RECENT_TOKENS` (about 4 chars per token).
        recent_chars, size_cut = 0, len(self._history)
        while size_cut > 0:
            content = self._history[size_cut - 1].get("content", "")
            recent_chars += len(content) if isinstance(content, str) else len(str(content))
            if recent_chars > _COMPACTION_RECENT_TOKENS * 4:
                break
            size_cut -= 1
        compacted_count = max(compacted_count, size_cut)
        # Ensure we keep at least min_recent turns
        compacted_count = min(compacted_count, len(self._history) - min_recent)
        if compacted_count < 2:
            return None

        # Walk the cut backward to avoid breaking tool_use / tool_result
        # pairs. A user message containing tool_result blocks must stay with
        # the preceding assistant message that contains the matching tool_use.
        while compacted_count > 1:
            msg = self._history[compacted_count]
            if msg.get("role") != "user":
                break
            content = msg.get("content")
            if not isinstance(content, list):
                break
            has_tool_result = any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in content
            )
            if not has_tool_result:
                break
            # Cut before its assistant message so the pair stays in the recent
            # portion. One step: a second lands on the previous tool_result and
            # walks a tool loop back to the start, so nothing is ever compacted.
            compacted_count -= 1

        if compacted_count < 2:
            return None

        old_turns = self._history[:compacted_count]
        recent_turns = self._history[compacted_count:]

        # A prior summary carried forward from an earlier compaction isn't
        # new material — exclude it so re-summarizing a barely-grown summary
        # doesn't look worthwhile.
        new_old_turns = old_turns
        if (
            old_turns
            and isinstance(old_turns[0].get("content"), str)
            and old_turns[0]["content"].lstrip().startswith(_COMPACTED_MARKER)
        ):
            new_old_turns = old_turns[1:]

        def _approx_len(msgs: list[dict]) -> int:
            total = 0
            for m in msgs:
                content = m.get("content", "")
                total += len(content) if isinstance(content, str) else len(str(content))
            return total

        # Skip the LLM round-trip when the genuinely-new old turns are under
        # ~10% of what we'd re-send — folding them in wouldn't shrink history
        # enough to be worth the summarization call.
        new_old_len = _approx_len(new_old_turns)
        recent_len = _approx_len(recent_turns)
        if new_old_len < 0.10 * (new_old_len + recent_len):
            return None

        # Serialize old turns. Pull out any prior compacted summary so we
        # UPDATE it in place rather than summarize a summary (which compounds
        # loss every compaction).
        prior_summary = ""
        lines: list[str] = []
        for msg in old_turns:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            if isinstance(content, str):
                if content.lstrip().startswith(_COMPACTED_MARKER):
                    prior_summary = content
                    continue
                lines.append(f"[{role}]: {_clip_keep_cause(content, 2000)}")
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        if block.get("type") == "text":
                            lines.append(f"[{role}]: {_clip_keep_cause(block['text'], 1000)}")
                        elif block.get("type") == "tool_use":
                            # Head, not tail: a call's target (path, command) sits in
                            # its first fields, while the tail is the end of a written
                            # file body. The name is outside the clip and never lost.
                            args = _clip_keep_cause(
                                str(block.get("input", "")), 500, keep="head"
                            )
                            lines.append(f"[{role}/tool_use]: {block.get('name', '')}({args})")
                        elif block.get("type") == "tool_result":
                            lines.append(
                                f"[tool_result]: "
                                f"{_clip_keep_cause(str(block.get('content', '')), 500)}"
                            )

        old_text = "\n".join(lines)
        # Budgeted off the summariser's own window, clipped tail-biased, logged:
        # - `lines` is chronological, so `[:N]` dropped the newest folded turns —
        #   what `## Active state` / `## Blocked` / `## Remaining` are built from
        # - folded turns are *replaced*, so a clip loses them permanently
        # - a summary built from part of the turns must be visible as such
        input_budget_chars = _summarizer_input_budget(
            self._llm.router_model,
            len(prior_summary) + len(_SUMMARY_SYSTEM_PROMPT),
        )
        clipped = _clip_keep_cause(old_text, input_budget_chars)
        if clipped != old_text:
            logger.warning(
                "history summarization: input clipped %d -> %d chars "
                "(budget %d chars, %d turns folded)",
                len(old_text),
                len(clipped),
                input_budget_chars,
                len(old_turns),
            )
            old_text = clipped

        # Framed, with the instruction last: a bare transcript ending in the
        # agent's own words gets continued as the agent instead of summarized.
        conversation = (
            "Below is an earlier part of an agent's conversation, to compact. It is a "
            f"record to summarize, not a task to continue.\n\n<conversation>\n{old_text}\n</conversation>\n\n"
        )
        if prior_summary:
            user_content = (
                "PREVIOUS SUMMARY (update this in place — merge the new turns into it, "
                "don't restate it verbatim):\n"
                f"{prior_summary}\n\n"
                f"NEW TURNS TO FOLD IN:\n{conversation}"
                "Write the updated STATE RECORD now. Start with `## Goal`. "
                "Do not continue the task or speak as the agent."
            )
        else:
            user_content = (
                f"{conversation}Write the STATE RECORD for the conversation above now. "
                "Start with `## Goal`. Do not continue the task or speak as the agent."
            )

        # Set only where a durable compaction is recorded, and read at the end
        # of this function: the record's text must be the body built there, and
        # taking it in the same statement as the count is what keeps the marker
        # below out of it.
        recorded = False
        try:
            # Never above the client's own ceiling: a host that configures a
            # smaller `max_tokens` (or a distinct router model with a lower
            # output cap) would otherwise get a 400 on every compaction, and the
            # handler below logs only the exception type — proactive compaction
            # would be dead and invisible. Read through `_client_max_tokens` for
            # its defensive fallback: a client that doesn't expose the attribute
            # would otherwise make `min()` raise, and the raise lands in that
            # same blind `except`. Not `_turn_max_tokens`: that is the
            # streamed-call budget, which can be larger than what a non-streamed
            # call may ask for.
            output_budget_tokens = min(_SUMMARY_OUTPUT_BUDGET, self._client_max_tokens())
            summary_response = await self._llm.summarize(
                system=_SUMMARY_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_content}],
                max_tokens=output_budget_tokens,
            )
            # Reasoning models occasionally emit an empty visible message on the
            # first compaction attempt (e.g., hidden thinking consuming tokens or
            # a short empty stop). Retry once with an explicit direct-output cue
            # (skipping provider safety refusals, and doubling budget capped by
            # client ceiling if truncated) before giving up on compaction.
            if (
                not _SUMMARY_SECTION.search(summary_response.content or "")
                and summary_response.stop_reason not in _REFUSED_STOP_REASONS
            ):
                retry_budget = (
                    min(_SUMMARY_OUTPUT_BUDGET * 2, self._client_max_tokens())
                    if looks_truncated(summary_response, output_budget_tokens)
                    else output_budget_tokens
                )
                logger.info(
                    "history summarization: missing state record on first attempt "
                    "(stop_reason=%s) — retrying once (budget=%d)",
                    summary_response.stop_reason,
                    retry_budget,
                )
                try:
                    retry_response = await self._llm.summarize(
                        system=_SUMMARY_SYSTEM_PROMPT,
                        messages=[{
                            "role": "user",
                            "content": (
                                f"{user_content}\n\n"
                                "Output the concise markdown state record directly starting with "
                                "`## Goal` (no preamble or empty reply)."
                            ),
                        }],
                        max_tokens=retry_budget,
                    )
                except Exception as retry_exc:
                    logger.warning(
                        "history summarization: retry failed (%s) — keeping first outcome",
                        type(retry_exc).__name__,
                    )
                else:
                    summary_response = retry_response
                    output_budget_tokens = retry_budget
            # A truncated record is kept, not retried:
            # - hitting a cap 4x the requested length means the model ignored the
            #   length instruction, and more room only buys more of the same
            # - the record replaces the folded turns either way, so a partial one
            #   still beats leaving compaction to the reactive overflow path,
            #   which discards history outright
            # Logged so a record built from a cut-off generation is identifiable.
            if looks_truncated(summary_response, output_budget_tokens):
                logger.warning(
                    "history summarization: record truncated at budget %d tokens "
                    "(output_tokens=%s) — keeping the partial record",
                    output_budget_tokens,
                    summary_response.usage.output_tokens,
                )
            # An empty 200 reaches here: `raise_on_empty_response` returns early
            # on any truthy stop_reason, so a cut-off-before-any-text generation
            # is a "success" carrying no record. A reply with no record heading
            # counts as empty too (see `_SUMMARY_SECTION`).
            if not _SUMMARY_SECTION.search(summary_response.content or ""):
                if not last_resort:
                    # Proactive: nothing is broken yet, so decline rather than
                    # replace real turns with a fact-free line that can never
                    # self-heal (ENG-1274).
                    logger.warning(
                        "history summarization: no state record (stop_reason=%s), "
                        "keeping %d turns intact",
                        summary_response.stop_reason,
                        len(old_turns),
                    )
                    return False
                # Reactive: the request already overflowed. Folding the old turns
                # behind a factual marker keeps the newest ~40%; declining sends
                # the retry into `hard_truncate_history`, which keeps 4 messages.
                logger.warning(
                    "history summarization: no state record (stop_reason=%s), "
                    "folding %d turns behind a marker to survive the overflow",
                    summary_response.stop_reason,
                    len(old_turns),
                )
                summary = (
                    f"{len(old_turns)} earlier turns were dropped to fit the "
                    "context window. No summary of them is available."
                )
                # Deliberately not `recorded`: the host must not persist
                # and replay this as the conversation's summary. Sealed on top
                # of that: the folded turns are now gone rather than summarized,
                # so a LATER compaction would report them as covered by a
                # summary that never saw them — that one loses turns, where an
                # unrecorded compaction only costs a replay.
                self._compaction_sealed = True
            else:
                summary = summary_response.content
                # Record the compaction ONLY on success.
                recorded = True
        except Exception as exc:
            # Don't discard history on failure — losing the earlier turns is
            # worse than carrying them. Leave `self._history` untouched and let
            # the reactive overflow path handle it if the provider actually
            # rejects the request. Never silently: an unlogged swallow made a
            # dropped conversation indistinguishable from a successful
            # compaction (ENG-1274). Type name only; the message can quote
            # conversation-derived content.
            logger.warning(
                "history summarization failed (%s) — keeping %d turns intact",
                type(exc).__name__,
                len(old_turns),
            )
            return False

        # 3b-light: reference-only framing so the model treats this as compacted
        # history, not a fresh instruction, and never resumes superseded/cancelled
        # work after a compaction (which Anton's auto-continue verifier would
        # otherwise be nudged to do).
        summary_body = (
            f"{_COMPACTED_MARKER}\n"
            "Compacted record of earlier conversation, for REFERENCE ONLY — not a new "
            "request. The most recent user message takes priority; if the user changed "
            "direction, narrowed scope, or cancelled something, follow that and do NOT "
            "resume superseded work described below. Do not repeat approaches already "
            "recorded under Completed, Blocked, or Failed / Ruled Out; work on what is under Remaining.\n\n"
            f"{summary}"
        )
        summary_msg = {"role": "user", "content": summary_body}

        # `compacted_count` indexes the CURRENT history, which an earlier
        # compaction may already have rewritten as [summary, separator?, rest]:
        # its leading `_synthetic_prefix_len` entries are ours, not seed
        # messages, and everything after them starts where the last compaction
        # stopped. Counted before the prefix below replaces it.
        covered = min(
            self._seed_covered + max(0, compacted_count - self._synthetic_prefix_len),
            self._seed_len,
        )

        # If the recent portion starts with a user message, insert a minimal
        # assistant separator to avoid consecutive user messages (API error).
        if recent_turns and recent_turns[0].get("role") == "user":
            self._replace_history(messages=[
                summary_msg,
                {"role": "assistant", "content": "Understood — using that as reference."},
                *recent_turns,
            ])
            self._synthetic_prefix_len = 2
        else:
            self._replace_history(messages=[summary_msg, *recent_turns])
            self._synthetic_prefix_len = 1
        self._seed_covered = covered
        if recorded and not self._compaction_sealed:
            self._last_compaction = {"summary": summary_body, "covered_through": covered}
        # The conversation is written to cache again anyway, so memory can catch up.
        self._drop_memory_pin()
        return True

    def _compact_scratchpads(self) -> bool:
        """Compact all active scratchpads. Returns True if any were compacted."""
        compacted = False
        for pad in self._scratchpads.pads.values():
            if pad._compact_cells():
                compacted = True
        return compacted

    @staticmethod
    def _transient_backoff_delay(
        attempt: int, retry_after: float | None = None, max_delay: float = 30.0
    ) -> float:
        """Backoff for a transient-provider retry (ENG-673).

        Honors a provider `retry_after` when present (usually only on
        request-time 429/529 — the mid-stream 200 case carries none). Otherwise
        ~2s → ~10s → ~18s with ±20% jitter, so a fleet recovering from the same
        incident doesn't retry in lockstep against an already-struggling provider.

        ``max_delay`` caps a server-supplied hint. It defaults to the incident
        value; a rate limit passes a larger one, because there the hint is a
        real end time rather than a guess and clamping it to 30s would retry
        into a window that is still closed (ENG-1537).

        **A hint never retries FASTER than the curve** — it is a floor on the
        wait, not a replacement for it. Obeying a small hint verbatim ignores
        ``attempt`` entirely, and the gateway's small hints are the common case,
        not an edge one: an RPM denial computes ``ceil(deficit / refill)``,
        which at the deployed capacity/refill is always exactly 1, and a
        concurrency denial sends a flat 1 whose own config calls it a fake end
        time ("slots free on report, not on a clock"). Taken verbatim inside a
        90s budget that is ~90 retries of one denial. Only the TPM control
        produces hints large enough to be meaningful, and for those the hint
        still wins because it exceeds the curve.
        """
        base = (2.0, 10.0, 18.0)
        d = base[attempt] if attempt < len(base) else base[-1]
        d *= 0.8 + 0.4 * random.random()
        if retry_after is not None and retry_after > 0:
            return min(max(float(retry_after), d), max_delay)
        return d

    def _attempt_limit_error(
        self, exc: TransientProviderError, attempts: int
    ) -> ProviderOverloadedError:
        """The terminal for a transient that outlasted its retry count.

        Keeps anton's own typed message: it already says what happened ("The
        model provider returned 500.") and is the one detail that tells a user
        or a support thread which failure this was. Only the attempt count is
        new. Names the model that actually failed (planning or coding), so the
        card's provider lookup and its BYOK-vs-managed nudge are right.
        """
        detail = str(exc).rstrip()
        if detail and detail[-1] not in ".!?":
            detail += "."
        return ProviderOverloadedError(
            f"{detail} It did not recover after {attempts} attempts.",
            provider=getattr(exc, "provider", "") or "",
            model=(getattr(exc, "model", "") or "")
            or getattr(self._llm, "planning_model", "") or "",
        )

    async def _backoff_sleep(self, delay: float) -> bool:
        """Sleep `delay` seconds, waking early if the turn is cancelled.

        Returns True if cancelled during the wait, False if the full delay
        elapsed — so a user hitting stop during backoff aborts immediately
        instead of waiting out the incident (ENG-673).
        """
        try:
            await asyncio.wait_for(self._cancel_event.wait(), timeout=delay)
            return True  # _cancel_event fired
        except asyncio.TimeoutError:
            return False  # slept the full delay

    _IMAGE_REMOVED_PLACEHOLDER = (
        "[An image here could not be sent to the model and was removed "
        "automatically so this conversation could continue. Re-share it if you "
        "still need it referenced.]"
    )

    def _strip_image_blocks_from_history(self) -> int:
        """Replace every image block in history with a placeholder; return the
        count removed.

        Runs when the provider PERMANENTLY rejects content already in history.
        Retrying is pointless because the request is rebuilt from this same
        history every time — so unless the poison is removed, every later turn
        re-sends it and fails identically. That is the difference between a
        dead turn and a dead conversation.

        cowork-server does this in its own store (ENG-1992) and rebuilds the
        session each turn, so for that host this is a harmless no-op on a
        history about to be discarded. The standalone CLI keeps ONE long-lived
        session and has no such store: without this, its next turn re-sends the
        same image forever (review of #484). Doing it here makes the error
        message's promise true for every host rather than only the one that
        happens to implement it.

        Every image goes, not just the offending one: the provider's index is
        request-relative and cannot be mapped back to a history entry reliably
        across dialects. Blunt, and the same trade-off ENG-1992 already took.
        """
        removed = 0

        def _strip(content):
            nonlocal removed
            if not isinstance(content, list):
                return content, False
            out, changed = [], False
            for block in content:
                if not isinstance(block, dict):
                    out.append(block)
                    continue
                # Both shapes, matching the pair this file already uses at
                # its other two image sites. `turn_stream` accepts the
                # OpenAI-style `image_url` as public input and the provider
                # translates it onward, so stripping only `image` left that
                # shape in history to be re-sent on the next turn — the exact
                # failure this repair exists to stop (review of #484).
                if block.get("type") in ("image", "image_url"):
                    out.append({"type": "text", "text": self._IMAGE_REMOVED_PLACEHOLDER})
                    changed = True
                    removed += 1
                    continue
                if block.get("type") == "tool_result":
                    nested, nested_changed = _strip(block.get("content"))
                    if nested_changed:
                        out.append({**block, "content": nested})
                        changed = True
                        continue
                out.append(block)
            return (out if changed else content), changed

        for msg in self._history:
            if not isinstance(msg, dict):
                continue
            new_content, changed = _strip(msg.get("content"))
            if changed:
                msg["content"] = new_content
        return removed

    def _drop_render_screenshots(self) -> int:
        """Replace every render-check screenshot in history with a note that
        it was removed after a refusal; return how many went.

        For a model that may take no image input. Unlike
        `_strip_image_blocks_from_history`, this removes only images anton
        added itself: the findings beside each screenshot stay, and an image
        the person attached is left for that repair to judge. Checks keep
        their screenshots until `_confirm_render_screenshots_refused`.
        """
        return drop_refused_screenshots(self._history)

    def _confirm_render_screenshots_refused(self) -> None:
        """The request went through without the render-check screenshots, so
        they caused the refusal: say so in history, where a session seeded
        from it finds it (`screenshots_refused`), and attach none for the
        rest of the session."""
        confirm_refused_screenshots(self._history)
        self._render_screenshots_refused = True

    def _drop_refused_tool_images(self) -> int:
        """Replace every image a tool returned in history (what `read_image`
        loaded) with a note that it was removed after a refusal; return how
        many went.

        The counterpart of `_drop_render_screenshots` for the other images
        anton put in history itself. A render screenshot is left to that
        method, and an image the person attached to
        `_strip_image_blocks_from_history`. `read_image` keeps sending images
        until a request goes through without them
        (`_confirm_tool_images_refused`).
        """
        return drop_refused_tool_images(self._history)

    def _confirm_tool_images_refused(self) -> None:
        """The request went through without the tool images, so they caused
        the refusal: say so in history, where a session seeded from it finds
        it (`tool_images_refused`), and send no more for the rest of the
        session."""
        confirm_refused_tool_images(self._history)
        self._images_refused = True

    def _seal_dangling_tool_uses(self, reason: str = "interrupted") -> int:
        """Append synthetic `tool_result` blocks for any unmatched
        `tool_use` blocks in the last assistant message.

        Anthropic's API requires every assistant `tool_use` to be
        followed by a user message containing a `tool_result` for the
        same id. If `_stream_and_handle_tools` raised after the
        tool_use was committed to history but before the dispatcher
        appended its tool_result (e.g. an HTTP failure inside the LLM
        call, an exception in a tool handler), the next API request
        sees an orphan tool_use and returns a 400.

        Call this BEFORE appending any non-tool-result user message
        on an error path. It walks back to the last assistant turn
        with tool_use blocks and inserts a user message carrying
        synthetic `is_error: true` results for whichever ids didn't
        get acknowledged in the immediately following message.
        cowork-server's figure sources skip results marked is_error, so
        keep the flag on every result anton makes up itself.

        Returns the number of synthetic results inserted (0 if the
        history is already clean).
        """
        if not self._history:
            return 0
        # Find the last assistant message with tool_use blocks.
        last_assistant_idx = None
        for j in range(len(self._history) - 1, -1, -1):
            msg = self._history[j]
            if not isinstance(msg, dict):
                continue
            if msg.get("role") == "assistant":
                content = msg.get("content")
                if isinstance(content, list) and any(
                    isinstance(b, dict) and b.get("type") == "tool_use"
                    for b in content
                ):
                    last_assistant_idx = j
                break
        if last_assistant_idx is None:
            return 0
        assistant = self._history[last_assistant_idx]
        tool_use_ids = [
            b.get("id") for b in assistant["content"]
            if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("id")
        ]
        if not tool_use_ids:
            return 0
        # Gather the ids ALREADY acknowledged by the next message
        # (if any). The seal only adds what's missing.
        ack_ids: set = set()
        next_msg = (
            self._history[last_assistant_idx + 1]
            if last_assistant_idx + 1 < len(self._history)
            else None
        )
        if isinstance(next_msg, dict) and next_msg.get("role") == "user":
            nc = next_msg.get("content")
            if isinstance(nc, list):
                for b in nc:
                    if (
                        isinstance(b, dict)
                        and b.get("type") == "tool_result"
                        and b.get("tool_use_id")
                    ):
                        ack_ids.add(b["tool_use_id"])
        missing = [tid for tid in tool_use_ids if tid not in ack_ids]
        if not missing:
            return 0
        synth_blocks = [
            {
                "type": "tool_result",
                "tool_use_id": tid,
                "content": f"[{reason} — tool call did not complete]",
                "is_error": True,
            }
            for tid in missing
        ]
        if (
            isinstance(next_msg, dict)
            and next_msg.get("role") == "user"
            and isinstance(next_msg.get("content"), list)
        ):
            # Splice into the existing user message.
            next_msg["content"] = synth_blocks + next_msg["content"]
        else:
            # Insert a fresh user message right after the assistant.
            self._history.insert(
                last_assistant_idx + 1,
                {"role": "user", "content": synth_blocks},
            )
        # ACC: emit history_repair so detect_repair_churn can fire
        # when the LLM is generating malformed tool_use/result pairs
        # repeatedly. One repair is a hiccup; three in a turn is the
        # conversation derailing.
        self._acc_observe(
            "history_repair",
            {"reason": reason, "sealed_count": len(missing)},
            severity=5,
        )
        return len(missing)

    def hard_truncate_history(self, keep: int = 4) -> None:
        """Last-resort history truncation for persistent context overflow.

        Summarize-and-compact can fall flat when a single message is huge,
        or when the system prompt plus tools already exhaust context. This
        throws away everything except the last `keep` messages, preserving
        tool_use/tool_result pairing and the API rule that the first
        message must be from the user.

        In a tool loop every kept message is a tool row, and the retried
        planning call answers the last tool_result. So the tail keeps its
        leading assistant message: the placeholder user message goes before
        it, and dropping it would orphan the tool_result after it. When the
        kept tool_results are too large for the retry, the largest become
        stubs that ask the model to narrow the request and call the tool again.
        """
        if len(self._history) <= keep:
            return
        tail = list(self._history[-keep:])

        # Strip a leading user message's tool_result blocks: their tool_use
        # is in the dropped prefix, so nothing in the request calls them. A
        # user message with mixed content keeps its non-tool_result blocks;
        # one with nothing else goes. Repeat in case the next message is a
        # user message too.
        while tail:
            head = tail[0]
            role = head.get("role")
            if role == "user":
                content = head.get("content")
                if isinstance(content, list):
                    filtered = [
                        b for b in content
                        if not (isinstance(b, dict) and b.get("type") == "tool_result")
                    ]
                    if not filtered:
                        tail.pop(0)
                        continue
                    if len(filtered) != len(content):
                        tail[0] = {**head, "content": filtered}
            break

        # A kept tool result can be what overflowed on its own: a connector
        # result has no size cap. The largest kept results become stubs until
        # the rest fit a quarter of the planning model's window, which leaves
        # the other three quarters for the system prompt, the tools and the
        # reply. Every tool_use keeps its tool_result, and the retry fits.
        # Sizes count UTF-8 bytes, one per ASCII char, so text that packs more
        # tokens into each char, such as CJK at three bytes per char, counts
        # closer to what it costs.
        unstubbed_last = tail[-1] if tail else None
        tail = _stub_largest_results(messages=tail, model=self._llm.planning_model)

        placeholder = {
            "role": "user",
            "content": "[Earlier conversation was truncated due to persistent context overflow.]",
        }
        separator = {"role": "assistant", "content": "Understood."}
        # If the tail starts with assistant, the separator above would
        # land us with assistant→assistant. Drop the separator in that
        # case — the tail's first assistant message can directly
        # respond to the placeholder user message.
        if tail and tail[0].get("role") == "assistant":
            self._replace_history(messages=[placeholder, *tail])
        else:
            self._replace_history(messages=[placeholder, separator, *tail])
        # A stubbed last message replaces the outgoing list's last message, as
        # a merge does, so `turn_messages` reads that tool_result once: as the
        # stub the model saw. Each swap keeps the last tool_result message as
        # it is, or claims the stub that replaces it, so the latest segment
        # that holds a message ends with the one stubbed here. When no segment
        # holds one, the turn has appended nothing: the stubbed message is the
        # seed's and stays the seed's.
        if (
            tail
            and tail[-1] is not unstubbed_last
            and self._last_written_segment() is not None
        ):
            self._claim_merged_message(replaced=unstubbed_last)

        # A hard truncate discards the compacted summary — the turns it covered
        # are gone from history, so replaying it next turn would describe
        # material the host would also replay in full. Clear the record so
        # `last_compaction` reports None (keep-full-history), and seal it: what
        # survives here is a 4-message tail at an unknown offset, so nothing
        # later in this session can map a count back onto the seed.
        self._last_compaction = None
        self._compaction_sealed = True

    async def plan_with_recovery(
        self,
        *,
        system: str,
        tools: list[dict] | None = None,
        max_tokens: int | None = None,
        messages_factory: Callable[[], list[dict]] | None = None,
    ):
        """Call _llm.plan with three-tier ContextOverflowError recovery.

        Attempts, in order: normal → summarize+compact → hard-truncate.
        A fourth overflow propagates to the caller.

        `messages_factory` is re-invoked before each attempt so callers
        that build synthetic message lists (e.g. verification with an
        appended prompt) see the latest post-compaction history.
        """
        factory = messages_factory if messages_factory is not None else (lambda: self._history)
        # Defensive pre-flight — log a warning if the message list
        # would violate the role-alternation invariant that every
        # major chat API expects (strict on Anthropic / Mistral /
        # most OpenAI-compatible relays; soft-required on OpenAI for
        # output quality). Should never fire now that every append
        # routes through `_append_history`; catches future code paths
        # that forget the helper.
        def factory_validated():
            msgs = factory()
            self._validate_history_for_provider(msgs)
            return msgs

        kwargs: dict = {"system": system}
        if tools is not None:
            kwargs["tools"] = tools
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        # Native web tools are a per-session capability — forward to every
        # planning call automatically so callers don't have to remember.
        if self._native_web_tools:
            kwargs["native_web_tools"] = self._native_web_tools

        try:
            return await self._llm.plan(messages=factory_validated(), **kwargs)
        except ContextOverflowError:
            pass

        compacted = await self._summarize_history(last_resort=True)
        self._compact_scratchpads()
        if compacted:
            self._compacted_this_turn = True
            self._last_compaction_round = self._turn_tool_rounds
        try:
            return await self._llm.plan(messages=factory_validated(), **kwargs)
        except ContextOverflowError:
            pass

        self.hard_truncate_history()
        return await self._llm.plan(messages=factory_validated(), **kwargs)

    def _turn_has_datasources(self) -> bool | None:
        """Whether this turn has data sources, for the router's trace header.

        The vault's answer, raised to True by the host's own (a cloud turn's
        database and custom API connections never enter a vault). None when
        neither side knows.
        """
        has = _vault_has_connections(self._data_vault)
        hint = self._has_datasources_hint
        if hint:
            return True
        return hint if has is None else has

    def _emit_turn_cost(
        self,
        expected: TurnCost | None = None,
        exc: BaseException | None | object = _EXC_UNSET,
    ) -> None:
        """Close the turn's cost books: disarm the listener, resolve the
        terminal path, and emit the two reporting sinks (ENG-1288).

        Called from the turn's ``finally`` so it fires on every exit —
        normal completion, hand-backs, generator close (client disconnect /
        cancel), and errors. The in-flight exception, if any, wins the
        ``ended_by`` resolution; explicit marks set at the terminal sites
        (round_cap / handback_*) survive a clean exit; everything else is
        "completed".

        Post-turn background work (cerebellum flush, identity extraction)
        runs after this and is deliberately NOT attributed to any turn —
        the listener is disarmed here precisely so late usage can't leak
        into the next turn's books (stated ENG-1288 gap).
        """
        # Report the books this call was handed. A late async-generator
        # finalizer for an ABANDONED turn runs in a fresh task long after the
        # fact, by which point a newer turn may own the shared slot — but the
        # stale books still hold a complete, real turn, and dropping them lost
        # exactly the runaway the user just cancelled (#309 review). So: emit
        # whichever books came in, and let only the OWNING turn clear the slot.
        tc = expected if expected is not None else self._turn_cost
        if tc is None or tc.emitted:
            return
        tc.emitted = True  # the double-emit guard, now on the books themselves
        is_owner = self._turn_cost is tc
        if tc.ended_monotonic is None:
            # The owning turn is ending right now; a late finalizer is not — so
            # it reports up to the last LLM call rather than up to whenever
            # asyncio ran it (#309 review follow-up).
            import time as _t

            tc.ended_monotonic = (
                _t.monotonic()
                if is_owner or tc.last_activity_monotonic is None
                else tc.last_activity_monotonic
            )
        if is_owner:
            self._turn_cost = None
            try:
                self._llm.usage_listener = None
                self._llm.served_listener = None
            except Exception:
                pass

        # A caller that captured its own exception is authoritative — including
        # when it captured NOTHING (a clean turn), which is why this needs a
        # sentinel rather than `if exc is None`. `sys.exc_info()` returns
        # whatever the thread is CURRENTLY handling, including an exception the
        # caller had already caught before invoking the turn, and reading it on
        # a clean turn reported `error` for one that succeeded. The lookup
        # remains as a fallback for bare-session callers with no wrapping
        # handler to capture from (#309 review).
        if exc is _EXC_UNSET:
            exc = sys.exc_info()[1]
        cancelled = bool(
            getattr(self, "_cancel_event", None) and self._cancel_event.is_set()
        )
        # asyncio.CancelledError is the SHAPE USER STOP TAKES on the primary
        # host: cowork-server's RunHandle.cancel() calls task.cancel(), which
        # raises it inside the suspended generator frame — and nothing there
        # sets `_cancel_event` (that's anton's CLI only). Without it every
        # Stop filed as "error" (#309 review). GeneratorExit covers the
        # narrower case where the cancel lands exactly at a yield boundary.
        if isinstance(exc, (GeneratorExit, asyncio.CancelledError)) or cancelled:
            tc.ended_by = "cancelled"
            # Clear any error_type an earlier terminal already stamped. The
            # retry-exhausted site stamps one and then keeps going to produce
            # its apology — and a user who has sat through failed retries is
            # exactly the user who then presses Stop, so this path is ordinary,
            # not exotic. Leaving the stale value would let plain Stops appear
            # in an error-cause breakdown, which is the opposite of the point.
            tc.error_type = ""
            # Same reasoning for ENG-1361's fields, and the same site stamps
            # them: a Stop during the summarize call would otherwise book a
            # retry terminal that the turn never actually reached.
            tc.retry_terminal_reason = ""
            tc.provider_failure_kind = ""
            tc.provider_http_status = None
        elif exc is not None:
            tc.ended_by = "error"
            # The exception was in scope here and thrown away until ENG-1689,
            # so "error" covered a parse failure, a tool crash, a bad config
            # and an anton bug alike — indistinguishable in any query.
            tc.error_type = _safe_error_type(exc)
        elif tc.content_filtered:
            # A filtered reply wins over a hand-back's reason, so a client can tell the
            # filter stopped the reply and rerun. A filtered diagnosis after an answer
            # never marks the turn (`_stream_handback_diagnosis`).
            tc.ended_by = "content_filter"

        # Stamped at books-open; the live lookup remains only for bare-session
        # tests and the legacy non-streaming path.
        turn_index = tc.turn_index or (self._turn_count + 1)
        # Never let reporting break a turn — same contract as the analytics
        # sink below (ENG-1492).
        try:
            _root_cause_fields = self._root_causes.event_fields()
        except Exception:  # pragma: no cover - defensive
            _root_cause_fields = {}
        # Only on turns where Jev was asked, so other turns stay as before.
        _jev_fields = (
            {
                "jev_checks": str(tc.jev_checks),
                "jev_decided": str(tc.jev_decided),
                "jev_disagreements": str(tc.jev_disagreements),
                "jev_errors": str(tc.jev_errors),
                "jev_last_status": tc.jev_last_status,
                "jev_last_ms": str(tc.jev_last_ms),
                "jev_input_tokens": str(tc.jev_input_tokens),
                "jev_output_tokens": str(tc.jev_output_tokens),
                "jev_checks_without_usage": str(tc.jev_checks_without_usage),
                **(
                    {"jev_last_p_complete": f"{tc.jev_last_p_complete:.3f}"}
                    if tc.jev_last_p_complete is not None
                    else {}
                ),
            }
            if tc.jev_checks
            else {}
        )
        # Only on turns that made images (ENG-4024), so other turns' line
        # stays as before. by_role already carries `image=<model>:<tokens>/<calls>`.
        _image_log_fields = (
            {
                "image_input": str(tc.image_input_tokens),
                "image_output": str(tc.image_output_tokens),
            }
            if tc.image_input_tokens or tc.image_output_tokens
            else {}
        )
        logger.info(
            # `attempt` alongside `turn`: `turn_index` is a history position,
            # so two attempts of one turn used to produce two indistinguishable
            # log lines (ENG-2243). This line is also the ONLY forensics
            # surface that survives the collector allowlist (see the note
            # below) and, per ENG-2193, the only one a desktop customer has —
            # `cowork-server.log`, not PostHog. Without it the new analytics
            # property has no fallback at all.
            "turn_cost session=%s turn=%d attempt=%s ended_by=%s verification_skipped=%s "
            "grace_granted=%s grace_tokens=%d "
            "verifier_failure=%s verifier_error_type=%s tokens_total=%d "
            "input=%d output=%d cache_read=%d cache_creation=%d "
            "llm_calls=%d rounds=%d continuations=%d peak_context=%d duration_ms=%d "
            "by_role=%s %s%s%s",
            self._session_id, turn_index, tc.attempt_id, tc.ended_by,
            str(tc.verification_skipped).lower(),
            tc.grace_granted or "-", tc.grace_tokens,
            tc.verifier_failure, tc.verifier_error_type, tc.total_tokens,
            tc.input_tokens, tc.output_tokens, tc.cache_read_tokens,
            tc.cache_creation_tokens, tc.llm_calls, tc.rounds,
            tc.continuations, tc.peak_context_tokens, tc.duration_ms,
            ",".join(
                f"{role}={s.model}:{s.tokens}/{s.calls}"
                for role, s in sorted(tc.by_role.items())
            ) or "-",
            # Root-cause tally (ENG-1492), session-cumulative. Appended to the
            # SAME line rather than emitted separately so a turn's cost and the
            # failures behind it can never be read apart, and so this survives
            # the collector allowlist that silently dropped `turn_completed`'s
            # properties for weeks (ENG-1355) — the log is the sink that does
            # not depend on it.
            " ".join(f"{k}={v}" for k, v in _root_cause_fields.items()),
            "".join(f" {k}={v}" for k, v in _jev_fields.items()),
            "".join(f" {k}={v}" for k, v in _image_log_fields.items()),
        )

        # Script traffic never reaches the analytics sink (ENG-1692).
        #
        # A turn with NO session id AND zero LLM calls did nothing and belongs to
        # nobody: it is an eval, replay or test driver. Measured over 14 days to
        # 2026-08-20, that shape was 8,209 of 11,734 `turn_completed` events —
        # **70% of all volume, carrying 0 tokens** — from 15 machines. It made
        # the per-turn median come out at ZERO, which is impossible for a
        # completed turn, and would have set ENG-1286's spend ceiling from a
        # fabricated distribution.
        #
        # BOTH conditions are required, and each half alone deletes real data:
        #   * `llm_calls == 0` alone would drop 338 real turns that failed
        #     before reaching a model (ended_by error / retry_exhausted /
        #     cancelled, 88 installs) — real users hitting real errors.
        #   * a missing session id alone would drop cowork-server's connector
        #     probe, which legitimately runs a turn without one and spent 4.8M
        #     tokens over the same window.
        #
        # Two hosts run turns without a session id, not one (#379 review):
        # cowork-server's connector probe, and `anton chat` when episodic memory
        # is off — `chat.py`'s `current_session_id` is None whenever
        # `settings.episodic_memory` is False (user-settable, default True). The
        # probe survives on `llm_calls > 0`; a CLI turn that fails BEFORE its
        # first model call has neither half and is dropped with the scripts.
        #
        # That collateral is accepted, and measured rather than assumed: over 14
        # days, all 8,569 script-shaped events carry an EMPTY `harness`, while
        # every `harness="cli"` turn (26) is kept. So the observed loss is zero.
        #
        # `harness` is therefore a discriminator that could narrow this guard if
        # the loss ever becomes non-zero — deliberately not used yet, because it
        # would make a fix worth 70% of the volume depend on a field ENG-1695
        # flags as unreliable (33 turns already carry an empty harness from a
        # host that should set one). Trading a measured zero for that brittleness
        # is the wrong direction; revisit only with a real CLI case in hand.
        #
        # Deliberately BEHAVIOURAL, not a version test. The original plan gated
        # on `.dev` in the version; re-measured, that catches only 2,907 of the
        # 8,209 and misses the single largest contaminant (`2.26.8.18.1rc2`,
        # 5,253 events, no `.dev` in it). A version says what the software IS,
        # not who is running it — the same build is installed by a real tester
        # AND driven by a script, so `2.26.8.18.1rc2` holds 5,253 fake turns and
        # 16 real ones. No version rule can split that; this one does not try.
        #
        # No env override is needed to test the sink by hand: a developer running
        # a REAL turn has a session id and LLM calls, so it still emits.
        #
        # The log line above is deliberately NOT gated — whoever is running the
        # driver keeps full local diagnosability.
        if not self._session_id and tc.llm_calls == 0:
            return

        # Analytics sink — same settings-resolution pattern as the
        # ds_connect_* events (anton/tools.py): the session's settings when
        # the host provided AntonSettings, else a fresh resolve so
        # analytics_enabled / the CI drop still apply. send_event is
        # fire-and-forget and never raises. Numbers, names, and IDs only —
        # never conversation content (ENG-1288).
        try:
            settings = getattr(self, "_settings", None)
            # Held separately from the fallback below. `endpoint_class` must
            # describe THIS TURN's endpoint, and the fallback describes the
            # process environment — which is not the same thing on any host
            # that builds a session without passing settings (cowork-server's
            # connector probe does exactly that, and it is a live path). Where
            # the turn's own settings are absent, or are a `CoreSettings` that
            # has no provider fields at all, the honest answer is "unknown",
            # and `classify_endpoint` returns that for both.
            #
            # `llm_provider` below deliberately keeps reading the fallback:
            # changing an existing field's source is ENG-1695's call, not a
            # side effect of adding a new one.
            _turn_settings = settings
            if settings is None or not hasattr(settings, "analytics_enabled"):
                from anton.config.settings import AntonSettings

                settings = AntonSettings()
            from anton import __version__ as _anton_version
            from anton.analytics import send_event

            send_event(
                settings,
                "turn_completed",
                # Root-cause tally (ENG-1492). These are new property NAMES, so
                # they need ENG-1355's pass-through fix (or ENG-1495's direct
                # route) to reach PostHog at all — until then the log line above
                # is the only sink, and its absence here is not evidence the
                # classification is broken.
                **_root_cause_fields,
                **_jev_fields,
                ended_by=tc.ended_by,
                # Empty unless the turn ended on an exception — see
                # `TurnCost.error_type`.
                error_type=tc.error_type,
                # A completed-but-unverified turn (denied/latched verifier,
                # ENG-1632) must be excludable from the honest-stop
                # denominator without a per-conversation Langfuse hop.
                verification_skipped=str(tc.verification_skipped).lower(),
                # One-time grace(s) granted this turn — see
                # `TurnCost.grace_granted`. Empty string, not "-", to stay
                # consistent with how other unset string properties go out.
                grace_granted=tc.grace_granted,
                grace_tokens=str(tc.grace_tokens),
                # "Keep going" answers at a turn limit — see
                # `TurnCost.limit_continues`.
                limit_continues=str(tc.limit_continues),
                limit_message_continues=str(tc.limit_message_continues),
                # WHY the verifier produced no verdict (ENG-1858): the loop's
                # own truncated/transient/hard/denied class plus the content-
                # free exception type. Empty on verified turns. See
                # `TurnCost.verifier_failure`.
                verifier_failure=tc.verifier_failure,
                verifier_error_type=tc.verifier_error_type,
                # WHY the retry flow terminated + WHAT failed underneath
                # (ENG-1361). `ended_by`/`error_type` cannot express either:
                # the request-time and mid-stream terminals now raise the same
                # ProviderOverloadedError, and the `code` that splits the
                # rate-limit case is a card contract, not analytics. Empty
                # strings for turns that did not retry, consistent with every
                # other unset string property here.
                retry_terminal_reason=tc.retry_terminal_reason,
                provider_failure_kind=tc.provider_failure_kind,
                # `provider_http_status` is OMITTED rather than sent blank when
                # there was no status (a mid-stream failure carried a 200; a
                # connection error had no response at all). The transport is
                # string-typed, so a placeholder would have to be "" — which
                # sorts and groups alongside real statuses and makes the column
                # unusable. Absent is the honest encoding of absent.
                **(
                    {"provider_http_status": str(tc.provider_http_status)}
                    if tc.provider_http_status is not None
                    else {}
                ),
                tokens_total=str(tc.total_tokens),
                input_tokens=str(tc.input_tokens),
                output_tokens=str(tc.output_tokens),
                cache_read_tokens=str(tc.cache_read_tokens),
                cache_creation_tokens=str(tc.cache_creation_tokens),
                llm_calls=str(tc.llm_calls),
                rounds=str(tc.rounds),
                continuations=str(tc.continuations),
                peak_context_tokens=str(tc.peak_context_tokens),
                duration_ms=str(tc.duration_ms),
                # Per-role attribution: which model actually ran each role and
                # what it spent. `<role>_model` is the model the USER was on
                # for the conversational loop (planning) — the configured names
                # can drift from what ran, and dollars are only computable from
                # (model, tokens) pairs since a turn mixes rates. Roles are a
                # closed set, so these stay flat and queryable.
                planning_model=_role_model(tc, "planning") or str(
                    self._llm.planning_model or ""
                ),
                planning_tokens=_role_tokens(tc, "planning"),
                planning_calls=_role_calls(tc, "planning"),
                coding_model=_role_model(tc, "coding") or str(
                    self._llm.coding_model or ""
                ),
                coding_tokens=_role_tokens(tc, "coding"),
                coding_calls=_role_calls(tc, "coding"),
                router_model=_role_model(tc, "router"),
                router_tokens=_role_tokens(tc, "router"),
                router_calls=_role_calls(tc, "router"),
                # Image role (ENG-4024): `generate_image` calls. `image_tokens`
                # is text plus image tokens; the turn-wide image components
                # below say how much of the turn was pictures, the part that
                # bills at image rates.
                image_model=_role_model(tc, "image"),
                image_tokens=_role_tokens(tc, "image"),
                image_calls=_role_calls(tc, "image"),
                image_input_tokens=str(tc.image_input_tokens),
                image_output_tokens=str(tc.image_output_tokens),
                # Should always be 0. Emitted so the per-role sum reconciles
                # with tokens_total for ANY role a caller passes — `TurnCost.add`
                # folds anything outside `EVENT_ROLES` into this bucket, so a
                # novel role shows up here rather than vanishing. A non-zero
                # value is the alarm that some caller invented a role.
                unknown_tokens=_role_tokens(tc, UNKNOWN_ROLE),
                unknown_calls=_role_calls(tc, UNKNOWN_ROLE),
                # The provider label in the EMITTING HOST's own vocabulary,
                # drawn from one of two registries that do not share a value
                # space: anton's CLI dispatch has three values (anthropic /
                # openai / openai-compatible), cowork-server's has five (plus
                # gemini / minds-cloud). The same configuration therefore
                # reports differently depending on which host wrote it, because
                # a `@field_validator` rewrites `minds-cloud` on construction
                # while cowork-server's `setattr` overlay bypasses validation
                # (ENG-1695). An earlier comment here claimed this field
                # "separates gateway traffic from BYOK in queries" — it cannot,
                # and doing so undercounted the gateway by 18%. `endpoint_class`
                # below is the field that answers that; this one is left
                # deliberately un-normalised, since flattening the two
                # vocabularies would destroy `minds-cloud`, the one label that
                # is correct today.
                llm_provider=str(getattr(settings, "planning_provider", "") or ""),
                # Where the tokens actually went, from the resolved base-URL
                # host: local / mindshub / third-party (ENG-1689). Never the
                # URL itself — those carry internal corporate hostnames.
                endpoint_class=classify_endpoint(_turn_settings),
                harness=str(self._harness or ""),
                # WHERE the user was (desktop / web / cli), as opposed to which
                # agent ran (`harness`). Same value the Langfuse `surface:` tag
                # carries (ENG-1459); it was deliberately left off this event
                # then, on the grounds that PostHog's renderer events already
                # had it — but those ride a different distinct_id and cannot
                # split this row, and this row is where cost and outcome live
                # (ENG-1945). "" when the host did not say; never a guess —
                # `_validated_surface` already rejected anything unrecognised.
                surface=str(getattr(self, "_surface", None) or ""),
                # WHO ran the turn (ENG-2121). `user_id` becomes the event's
                # distinct_id in `anton.analytics._posthog_body`, so the turn
                # lands on the same PostHog person as sign-up, install and
                # payment and the staff/test exclusion reaches it. Opaque UUIDs
                # only, already validated at construction; "" when the host did
                # not say, and then the event stays keyed on the install.
                user_id=str(getattr(self, "_user_id", None) or ""),
                organization_id=str(getattr(self, "_organization_id", None) or ""),
                anton_version=_anton_version,
                # Join keys: the same session/turn identity the MindsHub
                # trace headers carry, so an analytics row links back to
                # its Langfuse trace (and through it, to the user) for
                # forensics.
                conversation_id=str(self._session_id or ""),
                turn_index=str(turn_index),
                # Unique per turn EXECUTION, where `turn_index` is a history
                # position that repeats across retries (ENG-2243). This is the
                # key `tool_completed` joins on; `turn_index` stays the field
                # the Langfuse trace name and the artifact index are built
                # from, so both readings remain available:
                #   COUNT(DISTINCT turn_attempt_id) -> attempts
                #   COUNT(DISTINCT conversation_id, turn_index) -> turns
                # Absent on a pre-ENG-2243 build: read that as "unknown",
                # never as a value.
                turn_attempt_id=tc.attempt_id,
            )
        except Exception:
            # Reporting must never affect the turn that just ran.
            pass

    def _emit_tool_completed(
        self,
        name: str,
        ok: bool | None,
        duration_ms: float,
        error_type: str,
        reason: str = "",
    ) -> None:
        """Per-tool-call analytics event (ENG-1486).

        ``reason`` is the handler's own ``ToolOutcome.reason``, taken so the
        root-cause class can be derived HERE rather than at each call site
        (ENG-2247 review). Deriving it here is what makes it impossible to
        forget: there is no cause argument a new dispatch path can omit, and a
        caller that passes no ``reason`` at all degrades to ``unclassified``
        — "we do not know why" — instead of to the empty string, which reads
        as "this call did not fail". Defaulting the CAUSE was the earlier
        shape and it failed in the wrong direction; making it required instead
        was worse still, since a missing argument raises ``TypeError`` at the
        CALL, outside this method's guard, and kills the turn over telemetry.

        **``reason`` is prose and must never be emitted.** It is a traceback
        line or a handler message and carries file paths and user input; that
        is the whole reason ``error_type`` was narrowed to a class name. It is
        consumed by ``_tool_failure_cause`` two lines down and never touched
        again — do not add it, ``rc.identifier`` or ``rc.key`` to the payload.
        ``test_no_prose_from_the_reason_reaches_the_payload`` and the
        exact-keys assertion both fail if you do.

        The verdict the dispatch loop already computes for the UI's
        ``tool_done`` marker, sent where it can be aggregated: without this,
        "which tools fail, how often, how slowly" is unanswerable — the
        gateway's vantage point is structurally wrong (67% of its tool spans
        are structured-output schemas that never return by design, and anton's
        own retries hide failures from it).

        ``ok`` is the definitive verdict, never a prose guess: ``True``/
        ``False`` from a caught exception or the handler's own
        ``ToolOutcome.ok``; ``None`` (an unmigrated handler, a cancelled exec)
        is reported as ``"unknown"`` rather than coerced either way.

        Payload is deliberately name + verdict + duration + exception CLASS
        + surface (a closed enum, ENG-1945) + the root-cause tier and class
        (both closed vocabularies, ENG-2247) plus the THREE join keys
        (``conversation_id``, ``turn_index``, ``turn_attempt_id``), and
        nothing else — ten keys, and the exact-keys assertion in
        ``test_tool_completed.py`` is what keeps that number honest. This
        paragraph is the privacy-audit enumeration, so keep it in step with
        the payload: arguments, result content and ``str(exc)`` routinely
        carry file paths, user data and credentials-adjacent strings — none
        of them may ever appear here.

        ``conversation_id`` / ``turn_index`` / ``turn_attempt_id`` mirror
        ``turn_completed``'s values exactly (same names, same derivation), so a
        tool failure spotted in PostHog joins to its parent turn row there and,
        via ``conversation_id`` → Langfuse ``sessionId``, to the gateway trace
        of the turn it happened in. All three already ride ``turn_completed``
        through this same sink — no new privacy surface.

        Prefer ``turn_attempt_id`` for that join: ``turn_index`` is a history
        position and repeats across every retry of the same turn, so
        ``(conversation_id, turn_index)`` matched more than one turn row for
        18.5% of these rows before ENG-2243.
        """
        try:
            # Same settings resolution as `_emit_turn_cost` above: the
            # session's settings when the host provided AntonSettings, else a
            # fresh resolve so analytics_enabled / the CI drop still apply.
            settings = getattr(self, "_settings", None)
            if settings is None or not hasattr(settings, "analytics_enabled"):
                from anton.config.settings import AntonSettings

                settings = AntonSettings()
            from anton.analytics import send_event

            # Derived here, not handed in — see the docstring. `reason` is
            # consumed and dropped; only the two closed-vocabulary tokens go on.
            _rc_tier, _rc_class = _tool_failure_cause(ok, reason)

            # send_event takes STRING values only — every extra is a wire
            # parameter (tests/test_ask_user.py:496 exists because a first
            # draft assumed a (name, props) shape).
            # The same derivation `_emit_turn_cost` uses at close-of-books:
            # the live TurnCost carries the authoritative index (an explicit
            # turn_id on the cloud path, the local counter otherwise), so the
            # values here and on the turn's own row can never disagree.
            _tc = getattr(self, "_turn_cost", None)
            turn_index = (
                getattr(_tc, "turn_index", 0) or (self._turn_count + 1)
            )
            # Read from the SAME books as `turn_index` above, so a tool row and
            # its parent turn row can never disagree about which attempt they
            # belong to (ENG-2243). Empty outside a turn — the tool ran with no
            # books open, which is not an attempt and must not be given an id
            # that looks like one.
            turn_attempt_id = str(getattr(_tc, "attempt_id", "") or "")
            send_event(
                settings,
                "tool_completed",
                # `tc.name` is model-generated: a hallucinated tool name is
                # real signal and SHOULD emit, but unbounded model output has
                # no business being a property value verbatim. Same idiom as
                # the dispatch loop's args_summary[:120].
                name=name[:200],
                ok="unknown" if ok is None else str(ok).lower(),
                duration_ms=str(int(duration_ms)),
                error_type=error_type,
                # Same derivation as `turn_completed`'s `surface` (ENG-1945),
                # so a tool row can be split by desktop / web without joining
                # to its parent turn first.
                surface=str(getattr(self, "_surface", None) or ""),
                conversation_id=str(self._session_id or ""),
                turn_index=str(turn_index),
                # WHY the call failed, in `root_cause.py`'s vocabulary
                # (ENG-2247). `error_type` above only fills in when the failure
                # was a RAISE; `scratchpad` — 79% of tool volume, 9.35% of it
                # failing — returns a verdict instead, so 83% of failures
                # reached analytics with no cause at all. Both empty on success
                # and on an unmigrated handler; see `_tool_failure_cause`.
                root_cause_tier=_rc_tier,
                root_cause_class=_rc_class,
                # Makes the tool -> turn join exact (ENG-2243). Before this,
                # `(conversation_id, turn_index)` matched every retry of the
                # same turn, so 18.5% of these rows joined to more than one
                # turn row and "which tools ran in the attempt that hit the
                # spend ceiling" had no answer.
                turn_attempt_id=turn_attempt_id,
            )
        except Exception:
            # Analytics must never affect the tool call that just ran.
            pass

    def spend_ceiling_reached(self) -> bool:
        """Public read of the turn's spend ceiling, for long-running tools.

        `generate_artifact` runs a whole pipeline inside a single tool-use
        round, so the loop-level check in `_spend_ceiling_stops_the_tool_loop`
        cannot see it overspend (I-20). It reads this instead of the private
        method — a tool reaching into `_`-prefixed session internals is how
        `_output_token_cap` ended up broken by a refactor (I-08).
        """
        return self._spend_ceiling_reached()

    def _spend_ceiling_reached(self) -> bool:
        """True when this turn has spent enough that it must stop and ask.

        Reads `TurnCost.total_tokens` — raw tokens, the unit the user's included
        allowance drains in (see `CoreSettings.max_turn_tokens` for why cache
        reads are NOT discounted here). Gated at `ceiling - reserve` so the
        hand-back's own call fits inside the promised ceiling.

        Returns False when the ceiling is disabled (0) or the books are closed,
        so a host on older settings, or any path that runs outside a turn, keeps
        exactly its pre-ENG-1286 behaviour.

        This is pure arithmetic and says nothing about whether the turn has done
        any WORK yet. An earlier version of this docstring claimed it could only
        fire after real work had happened, on the reasoning that every call site
        sits inside the tool loop; that is true of LLM calls and false of tool
        dispatches, which happen later in the same iteration. The per-round call
        site carries the progress condition explicitly — see
        `_spend_ceiling_stops_the_tool_loop`.
        """
        if self._max_turn_tokens <= 0 or self._turn_cost is None:
            return False
        return self._turn_cost.total_tokens >= self._spend_ceiling_gate()

    def _spend_ceiling_stops_the_tool_loop(self) -> bool:
        """Should the tool loop stop here on the spend ceiling?

        The ceiling, plus the one thing it must never do: end a turn that has
        dispatched no tools at all. The gate is checked at the TOP of a round,
        before dispatch, so on the first round a small ceiling would break the
        loop having run nothing — the user gets a "this used a lot of tokens"
        message for a task that never started.

        `TurnCost.rounds` is turn-wide (it accumulates across verifier-forced
        continuations, as does `self._turn_tool_rounds`), so `> 1` means at
        least one round has completed its dispatch — including rounds from an
        earlier continuation, which is why a continuation cannot hand out a
        fresh free round.

        Belt and braces with the reserve cap in `_spend_ceiling_gate`: that cap
        keeps the gate proportional to the ceiling, this keeps the guarantee true
        even for a ceiling smaller than a single call — a shape the settings
        floor is supposed to prevent, but which anton's own `max_turn_tokens`
        has no bounds on for CLI and host callers.
        """
        if not self._spend_ceiling_reached():
            return False
        rounds = self._turn_cost.rounds if self._turn_cost is not None else 0
        return rounds > 1

    def _spend_ceiling_gate(self) -> int:
        """The token total at which the turn must stop starting new work.

        Sits a reserve below the ceiling because two more calls are still coming
        after the last check that passed — the one that crosses the gate (the
        total is only read *between* calls, so the crossing is never observed
        mid-flight), and the hand-back. Sized from this turn's own
        `peak_context_tokens` rather than a constant: a turn carrying 190k of
        context per call overshoots a flat 200k reserve by roughly a full call.

        **The reserve is capped at half the ceiling**, and that cap is the whole
        reason small ceilings are usable. Without it the reserve bears no
        relation to the ceiling's size, so any ceiling at or below the reserve
        drove this to the `max(..., 1)` floor — the gate then tripped on the
        first check, before any tool had been dispatched, and the turn still
        paid for two calls. Measured at a 100k ceiling with 190k contexts: zero
        tools run, 400k spent, 300% over the number the user asked for. The cap
        binds only below ~2x the reserve; at the default it changes nothing.

        The bound this produces is close, not exact: the reserve is derived from
        `peak_context_tokens` (input + cache_read + cache_creation) but compared
        against `total_tokens`, which also counts output, so a turn can land
        over the ceiling by roughly two output budgets. See
        `test_total_is_bounded_by_the_ceiling` for the asserted form.

        `_spend_ceiling_grace_tokens` adds on top of that bound, not inside it:
        the reserve term above cancels out of the gate-plus-reserve landing
        point, so a granted grace overshoots the ceiling by roughly one more
        call, once per turn. Known gap: the grace is capped at
        `max_turn_tokens // 4`, so a single call costing more than that share
        overshoots past this bound — see `test_total_is_bounded_by_the_ceiling`.
        See `_grant_spend_ceiling_grace` for why the grace stays well under
        the reserve's own size otherwise.
        """
        peak = self._turn_cost.peak_context_tokens if self._turn_cost else 0
        reserve = min(
            max(_SPEND_CEILING_RESERVE, 2 * peak),
            max(self._max_turn_tokens // 2, 1),
        )
        return max(
            self._max_turn_tokens
            + self._spend_ceiling_grace_tokens
            + self._spend_ceiling_continued_tokens
            - reserve,
            1,
        )

    def _grant_spend_ceiling_grace(self) -> None:
        """Raise the gate once this turn, sized like ONE more call.

        Deliberately smaller than the reserve `_spend_ceiling_gate` nets this
        against: that reserve is sized for the TWO calls guaranteed to land
        after the gate trips (the crossing call, the hand-back). Reusing that
        same size for the grace cancelled the reserve outright and let a
        granted turn land back up near the ceiling — measured up to 1.5x the
        configured ceiling. Scaled by `peak_context_tokens` for the same
        reason the reserve is (a big-context turn's next call costs more),
        but at 1x peak and a lower floor, not 2x and the
        reserve's own floor, so the grant stays closer to "a bit more room"
        than "the reserve, again". Idempotent — a caller that checks
        `_spend_ceiling_grace_used` first never calls this twice, but a stray
        second call would just recompute the same amount, not stack it.
        """
        peak = self._turn_cost.peak_context_tokens if self._turn_cost else 0
        self._spend_ceiling_grace_tokens = min(
            max(_SPEND_CEILING_GRACE_FLOOR, peak),
            max(self._max_turn_tokens // 4, 1),
        )
        self._spend_ceiling_grace_used = True
        if self._turn_cost is not None:
            self._turn_cost.grace_tokens = self._spend_ceiling_grace_tokens
            self._turn_cost.grace_granted = "ceiling"

    def _limit_reached(self, limit: str) -> str:
        """Names the limit that stopped the turn.

        The user cannot act on "this took a lot of work": they need to know a
        per-request limit fired, so that a reply carries on. Reports the limit
        in force now, which a "Keep going" may already have raised.

        It names no setting that raises the limit, since the user often can't
        change one. cowork-server refuses an org member's write to the limits
        unless they are an org admin (`_require_org_admin_for` in
        cowork/api/v1/endpoints/settings.py). A self-hosted stack's recording
        proxy refuses every tester's (`decide`, with the limits among
        `SHARED_SETTING_NAMES`, in recording-proxy/recording_proxy/rules.py of
        cowork-self-hosted). Nothing tells the session which case it is in.
        """
        if limit == "spend_ceiling":
            ceiling = self._max_turn_tokens + self._spend_ceiling_continued_tokens
            return f"This task reached its limit of {ceiling:,} tokens per request"
        if limit == "time_limit":
            allowed = _duration_text(self._max_turn_seconds + self._time_limit_continued_s)
            return f"This task reached its time limit of {allowed} per request"
        cap = self._max_tool_rounds + self._round_cap_continued_rounds
        return f"This task reached its limit of {cap} steps per request"

    def _grant_limit(self, limit: str) -> None:
        """Raise `limit` for the rest of the turn: by `_LIMIT_CONTINUE_MULTIPLIER`
        times its configured size, or by `_TIME_LIMIT_CONTINUE_MULTIPLIER` for
        the time limit."""
        if limit == "time_limit":
            # One window from the answer, not from the old limit, so a long last
            # cell and the wait for the answer don't eat it; never past
            # `_TIME_LIMIT_MAX_CONTINUES` windows in all, which the host's
            # backstop and the turn key's lifetime are sized for.
            window = _TIME_LIMIT_CONTINUE_MULTIPLIER * self._max_turn_seconds
            elapsed = (
                int(time.monotonic() - self._turn_started_monotonic)
                if self._turn_started_monotonic is not None else 0
            )
            self._time_limit_continued_s = min(
                max(self._time_limit_continued_s + window, elapsed - self._max_turn_seconds + window),
                _TIME_LIMIT_MAX_CONTINUES * window,
            )
        elif limit == "spend_ceiling":
            self._spend_ceiling_continued_tokens += (
                _LIMIT_CONTINUE_MULTIPLIER * self._max_turn_tokens
            )
        else:
            self._round_cap_continued_rounds += (
                _LIMIT_CONTINUE_MULTIPLIER * self._max_tool_rounds
            )

    async def _ask_to_continue_past_limit(self, limit: str, user_message: str = ""):
        """Decide whether the turn keeps going past a limit.

        `limit` is "spend_ceiling", "round_cap" or "time_limit". Yields
        ``("event", ev)``, then ``("result", granted)``. Granted raises that
        limit for the rest of the turn (`_grant_limit`). Only a turn that can
        ask a person grants anything. With no one to ask (no elicitor that
        takes a choice, or no emitter, as in `turn()`), even a message saying
        "don't stop" grants nothing: it returns False and the caller hands back
        at the configured limit. "Can ask" is read from the elicitor the host
        injects, so this holds for `turn()` and cloud turns, which inject none
        when no one is there; a host that injects a choice elicitor on an
        unattended turn still lets that turn's message grant.
        Otherwise, two ways to grant, in order:

        1. The message that started this turn already says to keep going or
           finish. Honored once per limit per turn, with a progress line
           naming the limit, so the user is not asked what they just said.
        2. A "Keep going / Stop here" question naming the limit. "Stop
           here", Skip or a timeout returns False and the caller hands back
           as before.
        """
        if not self._can_ask_a_choice():
            yield "result", False
            return
        if limit == "time_limit" and self._max_turn_seconds > 0 and (
            self._time_limit_continued_s
            >= _TIME_LIMIT_MAX_CONTINUES * _TIME_LIMIT_CONTINUE_MULTIPLIER * self._max_turn_seconds
        ):
            yield "result", False
            return
        # The time limit always asks: "don't stop" in the message can't speak
        # for the extra hour, and the host extends the turn's credentials only
        # when the question is answered.
        if limit != "time_limit" and limit not in self._limits_passed_by_message and await self._user_authorized_finishing(
            user_message
        ):
            # Named before the grant, which would report the raised limit.
            note = f"{self._limit_reached(limit)}. Continuing, as you asked."
            self._limits_passed_by_message.add(limit)
            self._grant_limit(limit)
            if self._turn_cost is not None:
                self._turn_cost.limit_message_continues += 1
            yield "event", StreamTaskProgress(phase="analyzing", message=note)
            yield "result", True
            return
        inner = self._run_draining(self._continue_question(limit))
        try:
            async for kind, item in inner:
                if kind == "result" and item:
                    self._grant_limit(limit)
                    if self._turn_cost is not None:
                        self._turn_cost.limit_continues += 1
                yield kind, item
        finally:
            await inner.aclose()

    def _can_ask_a_choice(self) -> bool:
        """Whether a "choice" question can reach a person this turn: the same
        test `elicit` applies before publishing one. Inferred from what the
        host injects, so a host whose turn has no one to answer must not
        inject an elicitor that lists "choice". An approvals-only elicitor
        (APPROVAL_KIND) reads False here."""
        return (
            self.emitter is not None
            and self.elicitor is not None
            and "choice" in self.elicitor.supported_kinds
        )

    async def _user_authorized_finishing(self, user_message: str) -> bool:
        """Whether this turn's own message tells the agent to keep going.

        Any message counts, including the first: "don't stop until you're
        finished" in the original request is honored. A yes/no call on the
        cheap coding model (`_build_finish_authorization_request`), made only
        when a limit is reached and at most once per turn. Matching phrases
        would misread "keep going with a different approach". Any failure
        reads as no, which falls back to asking.
        """
        if self._finish_authorized is None:
            self._finish_authorized = False
            text = (user_message or "").strip()
            # Too long to send whole: ask instead. A truncated message could
            # drop a trailing restriction ("...but ask before going over my
            # token limit") while its opening "keep going" still verifies.
            if text and len(text) <= _FINISH_AUTHORIZATION_MAX_CHARS:
                try:
                    system, messages = _build_finish_authorization_request(text)
                    verdict = await self._llm.generate_object_code(
                        _FinishAuthorization,
                        system=system,
                        messages=messages,
                        max_tokens=_VERIFIER_TOKEN_BUDGETS[0],
                    )
                    self._finish_authorized = _finish_authorized(verdict, text)
                except Exception:
                    logger.warning(
                        "finish-authorization check failed; asking instead",
                        exc_info=True,
                    )
        return self._finish_authorized

    async def _continue_question(self, limit: str) -> bool:
        """The "Keep going / Stop here" question itself; True on Keep going."""
        from anton.core.interaction.elicit import AskOption, AskRequest, elicit

        if limit == "spend_ceiling":
            more = f"Allow up to {_LIMIT_CONTINUE_MULTIPLIER * self._max_turn_tokens:,} more tokens"
            cost = " Continuing uses more tokens."
        elif limit == "time_limit":
            more = f"Allow up to {_duration_text(_TIME_LIMIT_CONTINUE_MULTIPLIER * self._max_turn_seconds, more=True)}"
            cost = ""
        else:
            more = f"Allow up to {_LIMIT_CONTINUE_MULTIPLIER * self._max_tool_rounds} more steps"
            cost = ""
        request = AskRequest(
            prompt=f"{self._limit_reached(limit)}.{cost} Keep going?",
            options=(
                AskOption(value="continue", label="Keep going", detail=more, style="primary"),
                AskOption(
                    value="stop", label="Stop here",
                    detail="Summarize what is done and what remains",
                ),
            ),
            allow_custom=False,
            timeout_s=getattr(self.elicitor, "timeout_s", None),
        )
        # The time limit asks outside the model's question budget: a turn that
        # spent its questions would otherwise end at the limit without asking.
        # Its id says which limit asked: the web host extends the turn's model
        # key on Keep going to this question, and only this one.
        prefix = "limit:time:" if limit == "time_limit" else "limit:"
        answer = await elicit(
            self, f"{prefix}{uuid.uuid4().hex}", request, counted=limit != "time_limit",
        )
        return answer.status == "answered" and answer.values == ("continue",)

    @property
    def _continuation_pending(self) -> bool:
        """Whether this turn has resumed past an answer the user already read:
        a verifier continuation, a "Keep going" past the time limit, or a
        round taken for added user text (ENG-4194). A hand-back after any of
        them must announce itself (`cancels_continuation`)."""
        return (
            self._turn_continuations > 0
            or self._time_limit_resumed
            or self._user_input_rounds > 0
        )

    def _time_limit_reached(self) -> bool:
        """Whether this turn has run past its time limit. Never on a host that
        sets no limit, or outside a turn."""
        if self._max_turn_seconds <= 0 or self._turn_started_monotonic is None:
            return False
        allowed = self._max_turn_seconds + self._time_limit_continued_s
        return time.monotonic() - self._turn_started_monotonic >= allowed

    def _time_limit_notice(self) -> str:
        """The notice for a time-limit stop, worded like the other limits'."""
        return (
            f"{ANTON_NOTE} This task has run for as long as one request may. "
            "Pause here. Summarize what you have accomplished so far and what remains. "
            f"{_NO_GUESS_AT_LIMIT} "
            "Do NOT retry automatically — wait for the user's response. "
            + _limit_handback_clause(self._limit_reached("time_limit"))
            + _HANDBACK_NOT_USER_CLAUSE
        )

    def _spend_ceiling_notice(self) -> str:
        """The SYSTEM injection for a ceiling stop.

        Mirrors the round cap's pause-and-ask wording deliberately: the user
        already meets that shape when a long turn stops, and two different
        "I stopped, shall I go on?" behaviours would read as two different
        products. `Do NOT retry automatically` is what keeps this a question
        rather than a speed bump the model drives straight through.

        Deliberately does NOT quote a share of the user's allowance. The turn
        knows its token count but not the plan behind it — BYOK users have no
        MindsHub allowance at all — and inventing "you've used a quarter of your
        month" for them would be a confident lie. The model is told what it
        spent and asked to be honest that it was a lot.
        """
        spent = self._turn_cost.total_tokens if self._turn_cost is not None else 0
        return (
            f"{ANTON_NOTE} This turn has used {spent:,} tokens, which is a large amount "
            "of work for a single request and counts against the user's plan. "
            "Pause here. Summarize what you have accomplished so far and what "
            "remains. Be straightforward that this has already taken a lot of "
            "work, so the user can decide whether it is worth continuing. "
            "If you are on a good track and can finish, say so and ask if they'd "
            "like you to continue. "
            f"{_NO_GUESS_AT_LIMIT} "
            "Do NOT retry automatically — wait for the user's response. "
            + _limit_handback_clause(self._limit_reached("spend_ceiling"))
            + _HANDBACK_NOT_USER_CLAUSE
        )

    async def _jev_verdict(self, user_message: str | None) -> "_jev.JevVerdict | None":
        """Ask Jev for the verdict; None when it is off or the verifier isn't on MindsHub."""
        if not self._jev_enabled:
            return None
        provider = self._llm.coding_provider
        info = provider.export_connection_info()
        base_url = info.base_url or ""
        # BYOK and every other non-MindsHub route keep the LLM verifier.
        if classify_base_url(base_url) != ENDPOINT_MINDSHUB or not hasattr(provider, "current_api_key"):
            return None
        try:
            api_key = await provider.current_api_key()
        except Exception:
            return _jev.JevVerdict(error="credentials")
        if not api_key:
            return None
        # Traced like the LLM verifier it stands in for (same turn and harness);
        # without these headers the gateway files the check as direct-API use. Its
        # own role: it runs on Jev, not on any of the session's model slots.
        with call_role(JEV_CALL_ROLE):
            headers = provider.trace_headers()
        # Kept out of the conversation's session, so a refused check does not
        # mark the conversation failed.
        headers = _jev.detach_conversation(headers)
        if self._jev_http is None:
            # Same TLS setting as the provider, e.g. behind an intercepting proxy.
            self._jev_http = httpx.AsyncClient(timeout=self._jev_timeout_s, verify=info.ssl_verify is not False)
        result = await _jev.classify(
            base_url=base_url,
            api_key=api_key,
            headers=headers,
            model=self._jev_model,
            state={
                "request": (user_message or "").strip(),
                "transcript": _render_verify_transcript(self._history),
            },
            questions=_jev_questions(),
            timeout_s=self._jev_timeout_s,
            client=self._jev_http,
        )
        if result.error == "http_403":
            # MindsHub refuses Jev to this organization, for zero data retention
            # or an admin's model rule, and will refuse every later check too:
            # this session's later checks use the LLM verifier alone. A desktop
            # session spans the conversation; a hosted turn builds its own
            # session, so there it lasts the turn.
            self._jev_enabled = False
            logger.info("Jev refused (HTTP 403); verifying with the LLM for the rest of this session")
            client, self._jev_http = self._jev_http, None
            if client is not None:
                await client.aclose()
        return result

    def _jev_decides(self, result: "_jev.JevVerdict | None") -> bool:
        """Jev settles only a confident COMPLETE or WAITING; refusal labels are not calibrated."""
        return (
            result is not None
            and not result.error
            and result.status in ("COMPLETE", "WAITING")
            and result.p_status is not None
            and result.p_status >= self._jev_min_p
        )

    def _record_jev(self, result: "_jev.JevVerdict", decided: bool, llm_status: str | None) -> None:
        try:
            tc = self._turn_cost
            if tc is not None:
                tc.jev_checks += 1
                tc.jev_decided += int(decided)
                tc.jev_errors += int(bool(result.error))
                if not result.error and llm_status is not None and result.status != llm_status:
                    tc.jev_disagreements += 1
                tc.jev_last_status = result.status or result.error
                tc.jev_last_p_complete = result.p_complete
                tc.jev_last_ms = result.ms
                if result.input_tokens is None or result.output_tokens is None:
                    tc.jev_checks_without_usage += 1
                else:
                    tc.jev_input_tokens += result.input_tokens
                    tc.jev_output_tokens += result.output_tokens
            logger.info(
                "completion-verifier jev status=%s p=%s decided=%s llm=%s ms=%d model=%s error=%s",
                result.status or "-",
                "-" if result.p_status is None else f"{result.p_status:.3f}",
                str(decided).lower(), llm_status or "-", result.ms, result.model or "-", result.error or "-",
            )
        except Exception:  # pragma: no cover - defensive; bookkeeping must not break a turn
            logger.debug("completion-verifier jev bookkeeping failed", exc_info=True)

    async def _stream_handback_diagnosis(
        self,
        *,
        system: str,
        label: str,
        answered: bool,
        cancels_continuation: bool = False,
        limit: Literal["round_cap", "spend_ceiling", "time_limit"] | None = None,
    ):
        """Stream a hand-back diagnosis and persist exactly what the user read.

        Every hand-back path (STUCK, budget-exhausted, verifier-call failure,
        max tool rounds, and the two spend-ceiling gates) streams a
        model-generated message and then stops the turn. The message must be
        captured into history, because it — not the reply the verifier
        rejected — is what the user actually saw. Persisting it also keeps
        `history[-1]` an assistant message, which is what stops the post-loop
        fallback from re-appending the stale reply (ENG-1155).

        An empty diagnosis is logged rather than appended: an empty assistant
        turn would recreate the same out-of-sync history this exists to fix,
        and stale-but-real beats blank.

        `cancels_continuation` says a continuation boundary is pending, which
        the callers know from the continuation counter. It announces the
        hand-back so no consumer mistakes this diagnosis for the replacement
        answer that boundary promised.

        `answered` says the reply before the diagnosis is an answer
        (`_reply_answers`); the tool-loop stops have none. A diagnosis the
        provider's content filter stops is dropped; with no answer to end on, it
        is tried once more. When that try is filtered too, anton streams and
        saves the report `_handback_report` builds instead of calling the model
        a third time, so the user still reads where the turn stopped. With no
        answer, the diagnosis stands in for the reply, so its filtered calls
        mark the turn and it still ends `content_filter`. After an answer, a
        filtered diagnosis doesn't mark the turn, and a diagnosis call that
        fails is dropped too: the turn ends on the answer with the caller's
        reason.

        `limit` names the limit that stopped the turn, if one did; the report
        opens with `_limit_reached`'s sentence for it.
        """
        log = logging.getLogger(__name__)
        # Marks this diagnosis as an explanation, not the replacement answer a
        # pending continuation boundary promised. Without it a consumer takes
        # it for one and drops the answer the user actually read. Gated so a
        # turn that never continued is unchanged on the wire.
        if cancels_continuation:
            yield StreamTaskProgress(phase="handback", message="")
        # A turn with no answer of its own tries a filtered diagnosis once more;
        # one with an answer ends on it instead.
        for attempt in range(1 if answered else 2):
            diagnosis_response = None
            # Held until the call ends: a content filter marks a reply only in its
            # last event, after the text has streamed.
            held_text: list[StreamTextDelta] = []
            filtered = False
            # After an answer, this call's filter result is about the diagnosis, not
            # the turn's reply, so it doesn't mark the turn. With no answer, the
            # diagnosis is the reply, and a filtered one marks the turn.
            stream = self.plan_stream_with_recovery(system=system, book_filter=not answered)
            try:
                async for event in stream:
                    if isinstance(event, StreamTextDelta):
                        # Held text yields no event for the CLI to see Escape on, so check here.
                        watcher = self.escape_watcher
                        if self._cancel_event.is_set() or (watcher and watcher.cancelled.is_set()):
                            log.info("%s diagnosis cancelled while held — dropped", label)
                            self._drop_handback_note()
                            # Set here so the books say cancelled, then one event for the CLI to stop on.
                            self._cancel_event.set()
                            yield StreamTaskProgress(phase="analyzing", message="Cancelled")
                            return
                        held_text.append(event)
                        continue
                    if isinstance(event, StreamComplete):
                        diagnosis_response = event
                        filtered = event.response.stop_reason == "content_filter"
                        if not filtered:
                            for delta in held_text:
                                yield delta
                        held_text = []
                    yield event
            except Exception as exc:
                # The errors the turn handler re-raises for the host's cards still
                # end the turn: the person has to act on each one.
                if not answered or _is_provider_auth_error(exc) or isinstance(exc, _HOST_ACTION_ERRORS):
                    raise
                # Raised on, the turn handler would run the agent again on a history
                # that ends on this note, and that call's text streams live after the
                # answer. The held text never streamed, so dropping it ends the turn
                # on the answer.
                log.warning(
                    "%s diagnosis call failed after an answer — dropped, the turn ends "
                    "on the answer: error=%s",
                    label, _safe_error_detail(exc),
                )
                self._drop_handback_note()
                return
            finally:
                await stream.aclose()
            if not filtered:
                break
            log.warning(
                "%s diagnosis stopped by the provider's content filter — dropped (try %d)",
                label, attempt + 1,
            )
        text = (
            (diagnosis_response.response.content or "").strip()
            if diagnosis_response is not None and not filtered
            else ""
        )
        if filtered and not answered:
            # Dropping this one too would end the turn with no text at all.
            log.warning("%s diagnosis filtered on every try — sent anton's own report", label)
            report = _handback_report(
                reached=self._limit_reached(limit) if limit else None,
                steps=self._turn_steps,
            )
            yield StreamTextDelta(text=report)
            self._append_history({"role": "assistant", "content": report})
        elif filtered:
            self._drop_handback_note()
        elif text:
            self._append_history({"role": "assistant", "content": text})
        else:
            log.warning(
                "%s diagnosis returned no content — nothing appended; history "
                "keeps its existing tail (the pre-verification reply on the "
                "verifier paths, the injected SYSTEM pause message on the "
                "max-tool-rounds path, since the cap block appends that last)",
                label,
            )

    def _drop_handback_note(self) -> None:
        """Remove the hand-back's note once its reply is dropped, so the turn ends on the answer.

        Left in place, the user's next message merges into it. Only a standalone note goes: one
        merged into tool results (a list) would take those results with it.
        """
        last = self._history[-1] if self._history else None
        if (
            isinstance(last, dict) and last.get("role") == "user"
            and isinstance(last.get("content"), str)
            and last["content"].strip().startswith(_NOTE_PREFIXES)
        ):
            self._history.pop()

    async def plan_stream_with_recovery(
        self,
        *,
        system: str,
        tools: list[dict] | None = None,
        max_tokens: int | None = None,
        wait_note: str | None = None,
        messages_factory: Callable[[], list[dict]] | None = None,
        allow_native_web_tools: bool = True,
        book_filter: bool = True,
    ) -> AsyncIterator[StreamEvent]:
        """Streaming analogue of plan_with_recovery.

        Yields all events from the underlying plan_stream call. On
        ContextOverflowError, yields StreamContextCompacted, shrinks
        history (summarize+compact, then hard-truncate on a repeat
        overflow), and restarts the stream. A fourth overflow propagates.

        ``allow_native_web_tools=False`` suppresses the session's native web
        tools for this call. Default True, so every agent-loop caller is
        unchanged: there the tools are the point. It exists for the
        retry-exhausted wrap-up (ENG-1361 review of #433), which asks the model
        to STOP and explain a failure — handing it a research tool contradicts
        the instruction, and the prompt embeds the raw error, so a provider-side
        search could carry file paths or user content from it to a search
        backend. That call needs this method for the COMPACTION, not for the
        capabilities that ride along with it.

        ``book_filter=False`` keeps a content-filter stop on this call from
        marking the turn (`_book_content_filter`). Only a hand-back diagnosis
        after an answer passes it, since that call's filter result says nothing
        about the answer.
        """
        factory = messages_factory if messages_factory is not None else (lambda: self._history)
        # Same defensive pre-flight as plan_with_recovery — see the
        # comment there for the why.
        def factory_validated():
            msgs = factory()
            self._validate_history_for_provider(msgs)
            return msgs

        kwargs: dict = {"system": system}
        if tools is not None:
            kwargs["tools"] = tools
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if wait_note is not None:
            kwargs["wait_note"] = wait_note
        if allow_native_web_tools and self._native_web_tools:
            kwargs["native_web_tools"] = self._native_web_tools

        try:
            async for event in self._plan_stream_noting_drops(factory_validated, kwargs):
                if book_filter:
                    self._book_content_filter(event)
                self._confirm_user_inputs_read(event)
                yield event
            return
        except ContextOverflowError:
            pass

        compacted = await self._summarize_history(last_resort=True)
        self._compact_scratchpads()
        if compacted:
            self._compacted_this_turn = True
            self._last_compaction_round = self._turn_tool_rounds
            yield StreamContextCompacted(
                message="Context was getting long — older history has been summarized."
            )
        try:
            async for event in self._plan_stream_noting_drops(factory_validated, kwargs):
                if book_filter:
                    self._book_content_filter(event)
                self._confirm_user_inputs_read(event)
                yield event
            return
        except ContextOverflowError:
            pass

        self.hard_truncate_history()
        yield StreamContextCompacted(
            message="Context still exceeded limits — older history was hard-truncated."
        )
        async for event in self._plan_stream_noting_drops(factory_validated, kwargs):
            if book_filter:
                self._book_content_filter(event)
            self._confirm_user_inputs_read(event)
            yield event

    async def _plan_stream_noting_drops(
        self, messages: Callable[[], list[dict]], kwargs: dict
    ) -> AsyncIterator[StreamEvent]:
        """One planning stream; the model is told when the gateway dropped web search.

        The first drop is reported before any output, so that call restarts once
        with the note. The turn's later calls carry it until search runs again.
        """
        offered = "web_search" in (kwargs.get("native_web_tools") or ())
        while True:
            noted = offered and self._web_search_dropped
            call = {**kwargs, "system": kwargs["system"] + WEB_SEARCH_DROPPED_NOTE} if noted else kwargs
            dropped = False
            events = self._llm.plan_stream(messages=messages(), **call)
            async for event in events:
                if isinstance(event, StreamWebToolsDropped):
                    dropped = "web_search" in event.tools
                    if dropped and not noted:
                        break
                    continue
                yield event
            if offered:
                self._web_search_dropped = dropped
            if not dropped or noted:
                return
            logger.info("Web search was dropped by the gateway; restarting the call with a note")
            await events.aclose()

    def _book_content_filter(self, event: StreamEvent) -> None:
        """Note a call the provider's content filter stopped, so the turn ends naming it."""
        if (
            isinstance(event, StreamComplete)
            and event.response.stop_reason == "content_filter"
            and self._turn_cost is not None
        ):
            logger.warning(
                "model call stopped by the provider's content filter; the turn ends content_filter"
            )
            self._turn_cost.content_filtered = True

    def _acc_observe(
        self,
        kind: str,
        detail: dict | None = None,
        *,
        severity: int = 1,
        round_idx: int = 0,
    ) -> None:
        """Safe-emit wrapper for ACC events.

        Returns silently when:
          - the ACC isn't attached (defensive — should always be set),
          - the cortex is disabled (`mode == "off"`), so observation
            without persistence is pointless,
          - `observe()` raises (e.g. unknown kind from a stale call site).

        Emit sites call this rather than touching `self._acc` directly
        so that adding/renaming kinds, or turning the ACC off via a
        future env var, lives in one place.
        """
        acc = getattr(self, "_acc", None)
        if acc is None:
            return
        if getattr(self, "_acc_mode", "passive") == "off":
            return
        cortex = getattr(self, "_cortex", None)
        if cortex is not None and getattr(cortex, "mode", "") == "off":
            return
        try:
            acc.observe(kind, detail or {}, severity=severity, round_idx=round_idx)
        except ValueError:
            # Unknown event kind from a stale emit site — log via the
            # cerebellum's logger contract once we have one; for now,
            # swallow so observation drift never breaks a turn.
            pass

    def _acc_maybe_nudge(self, tool_results: list[dict]) -> int:
        """Layer 2 — mid-turn nudging.

        If `ANTON_ACC_MODE == "active"`, run the ACC's per-round
        detection pass and append any newly-fired lessons as text
        blocks INSIDE the `tool_results` content list. They piggy-back
        on the user-role message that's about to be appended to
        history, so the LLM sees them on its very next round.

        Why text blocks alongside tool_result blocks (vs. a separate
        user message)? Anthropic's API allows a user message to mix
        types in its content array. Reusing the same message keeps the
        nudge tightly bound to the round that produced it and avoids
        introducing a new consecutive-user-message edge case that the
        history validator would have to learn about.

        Returns the number of nudges appended (mostly for tests /
        observability). Zero in passive mode, zero when no detectors
        newly fired.
        """
        if getattr(self, "_acc_mode", "passive") != "active":
            return 0
        acc = getattr(self, "_acc", None)
        if acc is None:
            return 0
        try:
            lessons = acc.at_round_n()
        except Exception:
            # Defensive: a buggy detector should never crash the turn.
            # Layer 1 still drains at end-of-turn so we lose nothing.
            return 0
        if not lessons:
            return 0
        for lesson in lessons:
            tool_results.append({
                "type": "text",
                "text": (
                    f"[Anton self-check — {lesson.detector}] {lesson.rule} "
                    "(This is an automatic mid-turn observation from your own "
                    "monitoring layer, not a user message.)"
                ),
            })
        return len(lessons)

    def _track_memory_write(self, task: asyncio.Task) -> None:
        """Register fire-and-forget memory encoding so a host that tears down at
        end of turn can await it instead of guessing at a settling delay."""
        self._memory_writes.add(task)
        task.add_done_callback(self._memory_writes.discard)

    async def settle_memory_writes(self) -> None:
        """Await memory encoding still in flight. No-op when none is pending.

        The cloud pod runs one turn and exits, so a `memorize` on the final round
        would otherwise die before its task ran.
        """
        if self._memory_writes:
            await asyncio.gather(*tuple(self._memory_writes), return_exceptions=True)

    @property
    def _background_memory_active(self) -> bool:
        """Whether automatic end-of-turn memory passes may run."""
        return (
            getattr(self, "_background_memory", True)
            and self._cortex is not None
            and self._cortex.mode != "off"
        )

    def _schedule_acc_flush(self) -> None:
        """Drain the ACC's turn buffer into Engrams and clear it.

        Parallel to `_schedule_cerebellum_flush()`: same fire-and-
        forget contract, same end-of-turn slot. The ACC's detectors
        are pure functions (no LLM call), so running them is cheap;
        the only async work is `cortex.encode()`, which writes the
        lessons to disk. We still wrap it in `asyncio.create_task`
        so the user-facing reply isn't blocked on file I/O.

        Best-effort: if there's no event loop (sync test, edge case),
        we drop the buffer rather than raise.
        """
        acc = getattr(self, "_acc", None)
        if acc is None:
            return
        cortex = getattr(self, "_cortex", None)
        # getattr: these schedulers are also driven on duck-typed session stubs.
        if (cortex is None or getattr(cortex, "mode", "") == "off"
                or not getattr(self, "_background_memory", True)):
            acc.clear()
            return

        lessons = acc.at_end_of_turn()
        if not lessons:
            acc.clear()
            return

        engrams = [
            Engram(
                text=l.rule,
                kind=l.kind,         # always / never / when from the detector
                scope="global",      # ACC lessons are cross-project
                confidence="high",   # detectors only fire on confirmed patterns
                source="consolidation",
            )
            for l in lessons
        ]

        # Check for a running event loop first so we don't construct a
        # coroutine object only to drop it (which triggers an unawaited-
        # coroutine warning). ACC learning is best-effort, same as
        # cerebellum learning — if there's no loop we drop the buffer.
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            acc.clear()
            return

        async def _drain() -> None:
            try:
                await cortex.encode(engrams)
            finally:
                acc.clear()

        asyncio.create_task(_drain())

    @staticmethod
    def _background_context(trace: TraceContext | None) -> contextvars.Context:
        """A context for background work of the turn `trace` identifies.

        LLM calls made in it are attributed to that turn, but kept out of the
        conversation's session (see `detached_from_session`). Tasks started in
        it inherit it.
        """
        context = contextvars.copy_context()
        if trace is not None:
            context.run(set_trace_context, detached_from_session(trace))
        return context

    def _spawn_background(self, coro, trace: TraceContext | None) -> asyncio.Task:
        """Start `coro` as background work of the turn `trace` identifies."""
        return asyncio.create_task(coro, context=self._background_context(trace))

    def _schedule_cerebellum_flush(self, trace: TraceContext | None = None) -> None:
        """Fire the cerebellum's batched diff pass without blocking the turn.

        The cerebellum buffered any errored / warning cells across the
        turn via its observer hooks. Now we kick off the (at most one)
        LLM diff call as a background task — the user gets their reply
        immediately, and any extracted lessons get encoded into the
        existing wisdom store before the next turn typically begins.

        Best-effort: if there's no buffered work or no event loop, this
        is a no-op. Exceptions in the background task are swallowed
        because they're already logged inside cerebellum.flush().

        Drops the buffer without a model call when automatic memory passes
        are off (`_background_memory_active`): the host turned them off, there
        is no cortex, or memory mode is "off", where `cortex.encode` would
        discard every lesson the diff call paid for.
        """
        cb = getattr(self, "_cerebellum", None)
        if cb is None:
            return
        if not self._background_memory_active:
            cb.reset()
            return
        if cb.buffered_count == 0:
            return
        try:
            self._spawn_background(cb.flush(), trace)
        except RuntimeError:
            # No running loop (e.g. called from a sync context in tests).
            # Cerebellum learning is best-effort, so just drop the buffer.
            cb.reset()

    def _open_ds_turn_scope(self) -> None:
        """Open this turn's DS_* scope and rebuild it from the session's vault.

        Rebuilt here rather than trusted from the host: the pod builds its
        session in a `run_in_executor` worker, whose ContextVar writes never
        reach this task, which would leave the turn scrubbing against nothing.
        """
        begin_ds_turn_scope()
        if self._data_vault is None:
            return
        try:
            restore_namespaced_env(self._data_vault)
        except Exception:
            logger.warning(
                "Could not rebuild this turn's DS_* scrub state", exc_info=True
            )

    async def turn(self, user_input: str | list[dict]) -> str:
        """Non-streaming compatibility wrapper over `turn_stream`.

        Runs with `enable_interaction=False` (no ask_user choice questions).
        Returns `history[-1]`'s content rather than reading the event
        stream, which can carry accounting-only events and tool preamble
        text instead of the real reply.
        """
        async for _event in self.turn_stream(user_input, enable_interaction=False):
            pass
        # A dropped hand-back leaves anton's own note last; the reply is the one before it.
        tail = list(self._history)
        while tail and tail[-1].get("role") == "user" and isinstance(tail[-1].get("content"), str) \
                and tail[-1]["content"].strip().startswith(_NOTE_PREFIXES):
            tail.pop()
        last = tail[-1] if tail else None
        if not isinstance(last, dict) or last.get("role") != "assistant":
            return ""
        content = last.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            )
        return ""

    def add_user_input(self, addon_id: str, text: str) -> bool:
        """Queue *text* for the running turn. False when no turn is running or
        the text is past this turn's limits (`_MAX_USER_INPUTS_PER_TURN`,
        `_MAX_USER_INPUT_CHARS`, `_MAX_USER_INPUT_TURN_BYTES`), so the caller
        keeps it as the next task instead. Thread-safe."""
        size = len(text.encode("utf-8", "replace"))
        with self._user_input_lock:
            if not self._user_input_turn_running:
                return False
            if (
                len(text) > _MAX_USER_INPUT_CHARS
                or self._user_input_count >= _MAX_USER_INPUTS_PER_TURN
                or self._user_input_bytes + size > _MAX_USER_INPUT_TURN_BYTES
            ):
                logger.info("added user input refused: past this turn's limits")
                return False
            self._user_input_count += 1
            self._user_input_bytes += size
            self._user_inputs.append({"id": addon_id, "text": text})
            return True

    def withdraw_user_input(self, addon_id: str) -> bool:
        """Remove an added text the model has not been shown. False when it
        was already shown (even by a call still running) or is unknown."""
        with self._user_input_lock:
            for i, entry in enumerate(self._user_inputs):
                if entry["id"] == addon_id:
                    del self._user_inputs[i]
                    return True
            return False

    def take_unread_user_inputs(self) -> list[dict]:
        """Return and clear what the model never read, as ``{"id", "text"}``
        dicts. The host runs them as the next task once the turn ends.

        Includes text shown to a model call that never completed (it failed,
        or the turn was cancelled first); its block is taken back out of the
        history so the next task does not carry it twice."""
        with self._user_input_lock:
            in_flight, self._user_inputs_in_flight = self._user_inputs_in_flight, []
            unread, self._user_inputs = self._user_inputs, []
        self._drop_user_input_blocks([e["block"] for e in in_flight])
        return [{"id": e["id"], "text": e["text"]} for e in in_flight + unread]

    def _reset_user_inputs(self) -> None:
        """A new turn: nothing left over from the last one, fresh limits and marker."""
        with self._user_input_lock:
            self._user_inputs = []
            self._user_inputs_in_flight = []
            self._user_input_count = 0
            self._user_input_bytes = 0
            self._user_inputs_seen = []
            self._user_input_marker = secrets.token_hex(8)

    def _take_user_input_block(self) -> dict | None:
        """Move unread added text into one text block for the model, at most
        `_MAX_USER_INPUT_BLOCK_CHARS` of it (the rest waits for the next step).
        Each message is wrapped in a ``user_addition`` tag carrying this
        turn's marker; tags inside the text are stripped. The entries stay
        in flight until a model call that saw the block completes
        (`_confirm_user_inputs_read`). None when nothing is unread."""
        marker = self._user_input_marker
        taken: list[dict] = []
        parts: list[str] = []
        used = 0
        with self._user_input_lock:
            while self._user_inputs:
                entry = self._user_inputs[0]
                text = _USER_INPUT_TAG_RE.sub("", scrub_credentials(entry["text"])).strip()
                part = f'<{_USER_INPUT_TAG} id="{marker}">\n{text}\n</{_USER_INPUT_TAG}>'
                if taken and used + len(part) > _MAX_USER_INPUT_BLOCK_CHARS:
                    break
                self._user_inputs.pop(0)
                taken.append(entry)
                parts.append(part)
                used += len(part)
            if not taken:
                return None
            block = {"type": "text", "text": f"{_USER_INPUT_PREFIX}\n" + "\n".join(parts)}
            self._user_inputs_in_flight.extend(
                {"id": e["id"], "text": e["text"], "block": block} for e in taken
            )
        return block

    def _confirm_user_inputs_read(self, event: StreamEvent) -> None:
        """On a completed model call, the in-flight added text has been read:
        tell the host (`on_user_input_read`). A failing callback must not end
        the turn."""
        if not isinstance(event, StreamComplete):
            return
        with self._user_input_lock:
            read, self._user_inputs_in_flight = self._user_inputs_in_flight, []
            self._user_inputs_seen.extend(e["text"] for e in read)
        callback = self.on_user_input_read
        if callback is None or not read:
            return
        try:
            callback([e["id"] for e in read])
        except Exception:
            logger.warning("on_user_input_read callback failed", exc_info=True)

    def _drop_user_input_blocks(self, blocks: list[dict]) -> None:
        """Take unread added-text blocks back out of the history. A message
        left holding only anton's note goes too; it was the last one, so the
        history still alternates."""
        if not blocks:
            return
        for msg in reversed(self._history[-6:]):
            content = msg.get("content")
            if msg.get("role") != "user" or not isinstance(content, list):
                continue
            kept = [b for b in content if not any(b is blk for blk in blocks)]
            if len(kept) == len(content):
                continue
            msg["content"] = kept
            leftover = [b for b in kept if not (
                b.get("type") == "text" and (b.get("text") or "").startswith(_NOTE_PREFIXES)
            )]
            if not leftover and msg is self._history[-1]:
                self._history.pop()

    def _verify_request_text(self, user_message: str | None) -> str | None:
        """The request the completion check judges: the turn's message plus
        whatever the user added that the model read, so a later "stop, don't
        send it" counts."""
        if not self._user_inputs_seen:
            return user_message
        added = "\n".join(
            f"- {_USER_INPUT_TAG_RE.sub('', scrub_credentials(t)).strip()}"
            for t in self._user_inputs_seen
        )
        return (
            f"{(user_message or '').strip()}\n\nThe user then added, while the work "
            f"ran (where these conflict with the request, the later message wins):\n{added}"
        )

    async def _dispatch_draining(self, tc):
        """Run one tool through `_run_draining`. The final item is
        ``("result", outcome)``, the ``ToolOutcome`` ``dispatch_tool`` returns,
        so the caller reads ``.content`` and ``.ok`` off it rather than
        receiving bare text. Callers must ``aclose()`` this generator."""
        inner = self._run_draining(
            self.tool_registry.dispatch_tool(
                self, tc.name, tc.input, tool_call_id=tc.id,
            )
        )
        try:
            async for item in inner:
                kind, payload = item
                if kind == "result" and payload.reason in UNANSWERED_QUESTION_REASONS:
                    # Latch before cleanup or result bookkeeping can raise and
                    # send the outer turn into automatic recovery.
                    self._unanswered_question = unanswered_question_line(payload.question, payload.reason)
                yield item
        finally:
            # Same-task close, so the inner `finally` cancels the dispatch on
            # a Stop rather than waiting for GC (hazard 4 below).
            await inner.aclose()

    def _unanswered_question_events(self, *, cancels_continuation: bool) -> list[StreamEvent]:
        """Close an unanswered turn once, including after bookkeeping fails."""
        if self._unanswered_question is None or self._unanswered_question_reported:
            return []
        if self._turn_cost is not None:
            self._turn_cost.ended_by = "question_unanswered"
        self._append_history({"role": "assistant", "content": self._unanswered_question})
        self._unanswered_question_reported = True
        events: list[StreamEvent] = []
        # This notice keeps the earlier answer instead of replacing it.
        if cancels_continuation:
            events.append(StreamTaskProgress(phase="handback", message=""))
        events.append(StreamTextDelta(text=self._unanswered_question))
        return events

    async def _run_draining(self, coro):
        """Run *coro* while forwarding whatever it emits out of band.

        Yields ``("event", ev)`` for each out-of-band event, then
        ``("result", value)`` with what *coro* returned. "Out of band" covers
        both an ``ask_user`` question (ENG-1276, #292), a turn-limit question
        (`_ask_to_continue_past_limit`) and a streaming tool's ``ToolProgress``
        markers (ENG-763) — ``dispatch_tool`` relays the latter through
        ``session.emitter`` too, since it has no other way to reach the
        caller while running inside this method's background task; both
        kinds arrive here as plain ``("event", ev)`` tuples, indistinguishable
        by this method. Four details are load-bearing:

        1. Cancelling BOTH futures in ``finally`` — ``asyncio.wait`` does NOT
           cancel its futures when the awaiting coroutine is cancelled. Without
           ``task.cancel()`` a Stop unwinds the turn while the tool keeps
           waiting on a human for the full timeout, holding its answer channel
           open; without ``getter.cancel()`` the pending ``emitter.get()``
           stays registered in the queue's ``_getters`` and asyncio later logs
           "Task was destroyed but it is pending!".
        2. The tail drain — events queued immediately before the tool
           returns (``StreamAskUserAnswered`` above all) would otherwise be
           dropped, leaving a live card that can never be retired. It is
           reachable because resolving ``asyncio.wait``'s waiter takes two
           ``call_soon`` hops (``_on_completion`` -> ``waiter.set_result`` ->
           our ``__wakeup``): an emit landing between those hops leaves the
           item sitting in ``Queue._queue`` with the getter still pending, so
           the loop breaks past it and only the tail drain recovers it. Pinned
           by ``test_an_event_emitted_one_hop_late_is_recovered_by_the_tail_drain``
           — that test is the reason to not delete this loop.
        3. ``task.result()`` rather than a bare ``await`` — ``asyncio.wait``
           never re-raises a completed task's exception, and the caller's
           ``except Exception`` is what turns a tool failure into a tool
           result for the model.
        4. Callers must ``aclose()`` this generator: if the turn is
           cancelled while we are suspended at a ``yield``, our ``finally``
           only runs on finalization, which GC would otherwise defer.
        """
        task = asyncio.create_task(coro)
        # Bound before the try: the `finally` cancels it, and if the first
        # `ensure_future` below raised, an unbound name there would turn the
        # real cause into a NameError.
        getter = None
        try:
            while True:
                getter = asyncio.ensure_future(self.emitter.get())
                done, _ = await asyncio.wait(
                    {task, getter}, return_when=asyncio.FIRST_COMPLETED
                )
                if getter in done:
                    yield ("event", getter.result())
                    continue
                # Cancel here, not only in the `finally`: the yields below are
                # suspension points, and a doomed-but-still-registered getter
                # would be handed any event emitted while the host processes
                # them. `gather` would then discard that event, and it would
                # not even be left in the queue for a later drain to recover.
                getter.cancel()
                break
            while not self.emitter.empty():
                yield ("event", self.emitter.get_nowait())
            yield ("result", task.result())
        finally:
            # Both futures, not just the dispatch: asyncio.wait cancels neither
            # of its own (that is hazard 1's premise), so a Stop landing while
            # we are parked in wait — a tool running without emitting, i.e. the
            # common Stop — would leave a pending emitter.get() registered in
            # the queue's _getters forever, and asyncio later logs
            # "Task was destroyed but it is pending!".
            task.cancel()
            pending = [task]
            if getter is not None:
                getter.cancel()
                pending.append(getter)
            await asyncio.gather(*pending, return_exceptions=True)

    async def turn_stream(
        self,
        user_input: str | list[dict],
        *,
        turn_id: int | None = None,
        trace_tags: list[str] | None = None,
        trace_metadata: dict[str, str] | None = None,
        enable_interaction: bool = True,
        request_text: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Streaming turn. Owns the out-of-band emitter's lifetime.

        `request_text` is what the user typed, for a host whose `user_input`
        also carries file listings. The style picker and geography check read
        it so a file name never decides what gets saved or built.

        `enable_interaction=False` skips creating the emitter (used by
        `turn()`, which has no listener for a mid-turn question).
        """
        # Before any tool task is spawned, so a connect made mid-turn registers
        # into a container this turn still holds.
        self._open_ds_turn_scope()
        if enable_interaction:
            self.emitter = TurnEmitter()
        self.question_count = 0
        self.answer_wait_s = 0.0
        self._unanswered_question = None
        self._unanswered_question_reported = False
        # Per-turn, so a long-lived session (the CLI reuses one across turns)
        # reports only what the CURRENT turn touched. Hosts that build a fresh
        # session per turn get the same result either way.
        self._artifacts_touched = set()
        self._images_this_turn = 0
        self._video_clips_this_turn = 0
        self._video_seconds_this_turn = 0
        self._audio_calls_this_turn = 0
        # Asked again each turn: search may be back.
        self._web_search_dropped = False
        # Re-decided at this turn's start (`_settle_image_offer`).
        self._image_offer = None
        self._artifacts_touched_complete = True
        self._page_checks = {}
        self._geography_requirements = {}
        self._artifact_geography_request = ""
        self._unverified_findings_listed = set()
        self._repair_cells = {}
        self._out_of_repairs = set()
        self._failed_views = {}
        self._turn_pages = TurnPages()
        # What the project held when this turn began: a cell may delete or
        # rename a file it wrote this turn without asking, not one from before.
        if self._write_gate is not None:
            await self._write_gate.begin_turn(manager=self._scratchpads)
        # Before the inner turn appends the user input, so `turn_messages`
        # starts where a slice of the seeded history would.
        self._start_turn_segments()
        self._user_input_rounds = 0
        self._reset_user_inputs()
        # A style-cards pick with "don't ask again" is remembered in code,
        # before the model sees it (ENG-5738).
        await remember_choice(self, request_text if request_text is not None else user_input)
        with self._user_input_lock:
            self._user_input_turn_running = True
        if self.on_user_input_ready is not None:
            try:
                self.on_user_input_ready()
            except Exception:
                logger.warning("on_user_input_ready callback failed", exc_info=True)
        # Bind the inner generator so we can close it explicitly. A bare
        # `async for` would leave it suspended at its own `yield` when a host
        # abandons this wrapper: GeneratorExit lands on OUR yield, the loop is
        # torn down, and the inner `finally` — which owns the turn-cost
        # terminal (`_emit_turn_cost`) — is left to the event loop's async
        # generator finalization, i.e. deferred to a fresh task with a copied
        # context, or to GC. `aclose()` on this wrapper must be a same-task
        # close all the way down. Pinned by
        # tests/test_turn_cost_terminals.py::test_abandoned_generator_still_emits_exactly_once.
        # Same discipline as `_dispatch_draining`'s point 4.
        inner = self._turn_stream_inner(
            user_input,
            turn_id=turn_id,
            trace_tags=trace_tags,
            trace_metadata=trace_metadata,
            request_text=request_text,
        )
        artifact_turn = None
        if self._workspace is not None and self._session_id:
            artifact_turn = begin_turn(self._workspace.artifacts_dir, str(self._session_id))
        self._artifact_turn = artifact_turn
        try:
            async for event in inner:
                yield event
        finally:
            # First, so text added during cleanup is refused and queued by the
            # host rather than accepted into a turn that will never read it.
            with self._user_input_lock:
                self._user_input_turn_running = False
            # Nested so the turn still closes when the inner turn's own
            # cleanup raises; a turn left open would record the next
            # between-turn swap as its own.
            try:
                await inner.aclose()
            finally:
                # After the cleanup above, which can still write artifacts.
                if artifact_turn is not None:
                    end_turn(artifact_turn)
                self._close_turn_segments()
                self.emitter = None

    async def _turn_stream_inner(
        self,
        user_input: str | list[dict],
        *,
        turn_id: int | None = None,
        trace_tags: list[str] | None = None,
        trace_metadata: dict[str, str] | None = None,
        request_text: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """The turn implementation. Yields events as they arrive.

        `trace_tags` / `trace_metadata` are optional, opaque annotations the
        host can attach to this turn's trace (forwarded to the MindsHub
        langfuse headers — see the provider's `_build_trace_headers`). They
        are deliberately generic: hosts can add arbitrary correlation data
        (e.g. an eval-run id) without any change to Anton.
        """
        user_input = _scrub_user_input(user_input)
        self._artifact_geography_request = (
            scrub_credentials(request_text) if request_text is not None
            else user_input if isinstance(user_input, str)
            else "\n".join(block.get("text", "") for block in user_input if block.get("type") == "text")
        )
        # The user's own words this turn, recorded as the turn starts: the
        # computer tool's link check compares links against them. Never read
        # back from history, where notices and summaries also sit.
        self._turn_user_text = self._artifact_geography_request
        # Stamp the inbound user turn here, not in _append_history: tool_result
        # and synthetic user-role messages also flow through append and must
        # NOT be stamped.
        stamped_input = _stamp_user_content(user_input, datetime.now(timezone.utc))
        self._append_history({"role": "user", "content": stamped_input})
        # A host may seed history with earlier turns' render screenshots.
        drop_older_screenshots(self._history)
        # A host that builds a session per turn seeds the notes that say the
        # model refused a screenshot, or a tool's image, in an earlier turn.
        if screenshots_refused(self._history):
            self._render_screenshots_refused = True
        if tool_images_refused(self._history):
            self._images_refused = True

        # Log user input to episodic memory
        if self._episodic is not None:
            content = (
                user_input if isinstance(user_input, str) else str(user_input)[:2000]
            )
            self._episodic.log_turn(self._turn_count + 1, "user", content)

        user_msg_str = (
            user_input
            if isinstance(user_input, str)
            else next((b["text"] for b in user_input if b.get("type") == "text"), "")
        )
        assistant_text_parts: list[str] = []
        _max_auto_retries = 2
        _retry_count = 0
        # Drops in a row, reset by each completed model call, so isolated
        # drops across a long turn do not add up to a failure. The turn-wide
        # count still caps a connection that keeps dropping.
        _drop_retries = 0
        _turn_drops = 0
        # The one resend this turn allows after the model refused a request
        # over a render-check screenshot (see the handler below), and whether
        # it still waits for a request that goes through without them. The
        # same pair for the images other tools returned (`read_image`).
        _screenshots_dropped = False
        _screenshot_drop_unconfirmed = False
        _tool_images_dropped = False
        _tool_image_drop_unconfirmed = False
        # Per-turn limit state, reset once per turn_stream() call rather than
        # in `_stream_and_handle_tools`, which retries re-enter: the grace
        # would re-arm and the step and auto-continue counts would restart.
        self._spend_ceiling_grace_used = False
        self._spend_ceiling_grace_tokens = 0
        self._spend_ceiling_continued_tokens = 0
        self._round_cap_continued_rounds = 0
        self._turn_tool_rounds = 0
        self._repeated_calls = RepeatedCalls()
        self._compacted_this_turn = False
        self._compaction_failures_this_turn = 0
        self._last_compaction_round = None
        self._turn_continuations = 0
        self._time_limit_continued_s = 0
        self._time_limit_resumed = False
        self._turn_started_monotonic = time.monotonic()
        self._turn_steps = []
        self._finish_authorized = None
        self._limits_passed_by_message = set()
        # ENG-673: a mid-stream provider failure that had NO prior retry (an
        # overload smuggled into an HTTP-200 stream) gets budget-bounded
        # backoff-and-retry — separate from the instant, count-bounded recovery
        # used for genuine errors. Accounted as TIME SLEPT (mirroring
        # `_rate_limit_slept`) rather than a wall-clock deadline so long tool
        # rounds or slow reasoning streams do not eat the retry budget, and
        # reset on forward progress (`StreamComplete`) under a turn-wide cap.
        # Request-time transients (real 5xx/429, connection errors) carry
        # session_backoff=False and skip this path.
        _transient_slept = 0.0
        _transient_total_slept = 0.0
        _transient_attempt = 0
        _max_turn_transient_slept = max(180.0, self._transient_budget_s)
        # ENG-1537: velocity rate-limits are budgeted separately from incidents
        # (see _rate_limit_budget_s) so neither starves the other in one turn.
        # Accounted as TIME SLEPT, not a wall-clock deadline: the cohort this
        # targets hits the ceiling repeatedly across a long turn, so denials
        # arrive minutes apart with real work between them. A deadline set on
        # the first denial would charge that work — tool rounds, continuations,
        # compaction — against the wait budget and exhaust it without ever
        # having waited 90s.
        _rate_limit_slept = 0.0
        # Its own attempt index too: a shared counter let a rate-limit wait
        # advance the INCIDENT curve (and vice versa), so an interleaved turn
        # jumped straight to the back of a curve it had never actually walked.
        _rate_limit_attempt = 0
        self._active_explainability = ExplainabilityCollector(
            self._explainability_store,
            turn=self._turn_count + 1,
            user_message=user_msg_str,
        )

        # Per-turn trace identity. The OpenAI provider reads this when
        # talking to MindsHub and attaches langfuse-style headers so the
        # router can attribute every LLM call (and any spans nested
        # inside this turn via tools / scratchpad) to the right session.
        # Tasks spawned during the turn inherit it. The end-of-turn memory
        # tasks start after it is reset, so they get it from `_background_context`.
        _turn_trace = TraceContext(
            session_id=self._session_id,
            turn_id=turn_id if turn_id is not None else self._turn_count + 1,
            harness=self._harness,
            surface=self._surface,
            tags=tuple(trace_tags or ()),
            metadata=trace_metadata or None,
            has_datasources=self._turn_has_datasources(),
        )
        _trace_token = set_trace_context(_turn_trace)

        # Open the turn's cost books and listen at the LLM-client narrow
        # waist — planning, coding (incl. verifier verdicts), and router
        # calls all report here (ENG-1288).
        # Stamp the SAME expression the trace context uses above — including an
        # explicit host-supplied `turn_id`. Deriving it independently from
        # `_turn_count` was correct only by accident (no host passes `turn_id`
        # today); the moment one does, the cost event and the Langfuse trace
        # would name different turns, which is the defect this stamping exists
        # to prevent. Consistent by construction, not by coincidence.
        self._turn_cost = TurnCost(
            turn_index=turn_id if turn_id is not None else self._turn_count + 1
        )
        _turn_cost_books = self._turn_cost
        self._llm.usage_listener = self._turn_cost.add
        self._llm.served_listener = self._turn_cost.record_served
        # The turn's open model calls, armed at the same narrow waist. Every
        # call this turn issues registers here, and the first one that runs
        # out its idle deadline latches so later calls fail at once.
        _turn_calls = ModelCallTracker()
        self.model_calls = _turn_calls
        _calls_token = arm_turn_tracker(_turn_calls)
        # The pad's generate_image() shares the turn's image cap and books its
        # calls in these books (`LocalScratchpadRuntime` reads it per cell).
        _images_token = arm_turn_images(TurnImageBudget(
            allowance=self._pad_image_allowance,
            take=self._take_pad_image,
            record_usage=functools.partial(_turn_cost_books.add, IMAGE_ROLE),
            spend_limited=self.spend_ceiling_reached,
        ))
        # The pad's generate_video() shares the turn's video allowance the same way.
        _videos_token = arm_turn_videos(TurnVideoBudget(
            allowance=self._pad_video_allowance,
            take=self._take_pad_video,
            spend_limited=self.spend_ceiling_reached,
        ))
        # And its audio helpers share the turn's audio calls.
        _audio_token = arm_turn_audio(TurnAudioBudget(
            allowance=self._pad_audio_allowance,
            take=self._take_pad_audio,
            spend_limited=self.spend_ceiling_reached,
        ))
        _tool_bridge = await self._ensure_tool_bridge()
        _bridge_token = arm_tool_bridge(_tool_bridge) if _tool_bridge is not None else None

        _turn_exc: BaseException | None = None
        _turn_raised = False
        # A wrap-up failure the retry-exhausted site has already booked, so
        # the finally keeps that terminal instead of filing it as "error".
        _booked_exc: BaseException | None = None
        # A continuation boundary no answer text has followed yet: a consumer
        # takes the next text for the answer that replaces the one it showed.
        _replacement_pending = False
        try:
            while True:
                try:
                    async for event in self._stream_and_handle_tools(user_msg_str):
                        if isinstance(event, StreamComplete):
                            _drop_retries = 0
                            _transient_slept = 0.0
                            _transient_attempt = 0
                        # The first model call after the drop sends the
                        # history without the dropped images; its completion
                        # shows they caused the refusal. Before the generator
                        # resumes, so the tools it runs next see the flag.
                        if _screenshot_drop_unconfirmed and isinstance(event, StreamComplete):
                            _screenshot_drop_unconfirmed = False
                            self._confirm_render_screenshots_refused()
                        if _tool_image_drop_unconfirmed and isinstance(event, StreamComplete):
                            _tool_image_drop_unconfirmed = False
                            self._confirm_tool_images_refused()
                        if isinstance(event, StreamTextDelta):
                            assistant_text_parts.append(event.text)
                            if event.text.strip():
                                _replacement_pending = False
                        elif isinstance(event, StreamTaskProgress) and event.phase in ("continuation", "handback"):
                            _replacement_pending = event.phase == "continuation"
                        yield event
                    break  # completed successfully
                except Exception as _agent_exc:
                    if self._unanswered_question is not None:
                        # An unanswered question is terminal even if subsequent
                        # bookkeeping failed. Never ask the model to recover it.
                        self._seal_dangling_tool_uses("the turn stopped after an unanswered question")
                        for event in self._unanswered_question_events(
                            cancels_continuation=_replacement_pending,
                        ):
                            if isinstance(event, StreamTextDelta):
                                assistant_text_parts.append(event.text)
                            yield event
                        _replacement_pending = False
                        break

                    # Token/billing limits, model-gate and view-only-workspace 403s, and endpoint/model
                    # 404s (ENG-1139) are deterministic — the auto-retry below
                    # would just re-send the same doomed request (and burn its
                    # budget) before failing anyway. Don't retry; let the chat
                    # loop / server map them to their cards.
                    if isinstance(_agent_exc, _HOST_ACTION_ERRORS):
                        raise

                    # LLMClient propagates a typed provider-auth 401 after a
                    # failed confirmation, or immediately after stream output
                    # to avoid replay. Either terminal refusal must reach the
                    # host's reconnect/update-key card.
                    if _is_provider_auth_error(_agent_exc):
                        raise

                    # A connection that died after the response started. It is
                    # counted, not timed like the incident window below: that
                    # window is wall-clock time from the turn's first transient,
                    # and one long stream outlasts it, so a second drop would
                    # end the turn without a retry. Same backoff and no recovery
                    # note, as for any provider blip.
                    if is_stream_drop(_agent_exc):
                        self._seal_dangling_tool_uses("interrupted by a transient provider error")
                        if _drop_retries < _max_auto_retries and _turn_drops < _MAX_TURN_DROPS:
                            delay = self._transient_backoff_delay(_drop_retries)
                            _drop_retries += 1
                            _turn_drops += 1
                            if await self._backoff_sleep(delay):
                                break
                            continue
                        _stamp_retry_terminal(
                            self._turn_cost, _agent_exc, "request_attempt_limit"
                        )
                        # At the turn cap the in-a-row count may have just reset; report the turn's total.
                        attempts = _drop_retries + 1 if _turn_drops < _MAX_TURN_DROPS else _turn_drops + 1
                        raise self._attempt_limit_error(_agent_exc, attempts) from _agent_exc

                    # ENG-673: a mid-stream transient failure that had NO prior
                    # retry (overload smuggled into a 200, or a truncated stream).
                    # Back off and retry the SAME step within a per-turn budget —
                    # do NOT inject a "you errored, change approach" note (it was
                    # a provider blip, not the model's fault) and do NOT spend the
                    # count-based retry budget reserved for genuine errors.
                    # Completed tool_results already sit in history and are never
                    # re-executed on retry (idempotency); we only seal any
                    # tool_use the interrupted stream left dangling so the retried
                    # request is valid. Request-time transients (real 5xx/429,
                    # connection errors) set session_backoff=False — the SDK
                    # already retried them, so they fall through to the fast
                    # count-based path below with their honest typed message.
                    if isinstance(_agent_exc, TransientProviderError) and _agent_exc.session_backoff:
                        # ENG-1537: a velocity rate-limit runs on its own budget
                        # and its own longer Retry-After cap. Incident retries
                        # keep the 30s per-incident budget and 30s clamp, but
                        # account time slept (like rate-limits) under a 180s
                        # turn-wide cap so healthy tool rounds do not burn it.
                        _rate_limited = _agent_exc.code == "rate_limited"
                        if _rate_limited:
                            remaining_budget = self._rate_limit_budget_s - _rate_limit_slept
                            max_delay = self._rate_limit_max_delay_s
                        else:
                            remaining_budget = min(
                                self._transient_budget_s - _transient_slept,
                                _max_turn_transient_slept - _transient_total_slept,
                            )
                            max_delay = 30.0
                        self._seal_dangling_tool_uses("interrupted by a transient provider error")
                        # A hint longer than we are willing to sleep: card NOW
                        # and name the interval, rather than sleeping the cap
                        # and then claiming "a moment" (ENG-1537 How #3). The
                        # user can decide about a five-minute wait; we cannot
                        # decide it for them by stalling the turn.
                        _hint = getattr(_agent_exc, "retry_after", None)
                        if _rate_limited and _hint is not None and _hint > max_delay:
                            _stamp_retry_terminal(
                                self._turn_cost, _agent_exc, "rate_limit_wait_too_long"
                            )
                            raise ProviderOverloadedError(
                                "Too many requests too quickly — the limit clears in about "
                                f"{int(_hint)}s. This isn't a credits problem.",
                                provider=getattr(_agent_exc, "provider", "") or "",
                                model=(getattr(_agent_exc, "model", "") or "")
                                or getattr(self._llm, "planning_model", "") or "",
                                code="rate_limited",
                                retry_after=_hint,
                            ) from _agent_exc
                        remaining = remaining_budget
                        if remaining > 0.5:
                            _attempt = (
                                _rate_limit_attempt if _rate_limited else _transient_attempt
                            )
                            delay = min(
                                self._transient_backoff_delay(
                                    _attempt, _agent_exc.retry_after, max_delay
                                ),
                                remaining,
                            )
                            if _rate_limited:
                                _rate_limit_attempt += 1
                                _rate_limit_slept += delay
                            else:
                                _transient_attempt += 1
                                _transient_slept += delay
                                _transient_total_slept += delay
                            # Tell the user WHY the turn is quiet. A silent
                            # 90s pause is indistinguishable from a hang, and
                            # that is how a correct wait gets reported as a
                            # freeze. The SSE keepalive holds the connection
                            # open; this holds the user's attention. Reuses the
                            # existing progress affordance rather than adding
                            # an event type, so the turn stays alive and the
                            # user never has to type "continue" (ENG-1537).
                            if _rate_limited:
                                yield StreamTaskProgress(
                                    phase="rate_limited",
                                    message=f"waiting {max(1, round(delay))}s before continuing",
                                    eta_seconds=delay,
                                )
                            if await self._backoff_sleep(delay):
                                # User cancelled during backoff — stop cleanly
                                # (like a normal stop), not with an error card.
                                break
                            continue
                        # Budget exhausted — fail with an actionable, honest error
                        # the server renders as the provider_overloaded card.
                        # Name the model that actually failed (planning OR coding),
                        # falling back to the session's planning model.
                        _model = (getattr(_agent_exc, "model", "") or "") or getattr(
                            self._llm, "planning_model", ""
                        ) or ""
                        if _rate_limited:
                            # Distinct code so cowork-server can render a
                            # wait-and-retry card instead of the out-of-credits
                            # one. Never say "incident": nothing is broken, and
                            # never imply credits — buying more cannot raise a
                            # per-minute ceiling (ENG-1537).
                            _stamp_retry_terminal(
                                self._turn_cost, _agent_exc, "rate_limit_wait_limit"
                            )
                            raise ProviderOverloadedError(
                                "Too many requests too quickly — the rate limit didn't "
                                "clear in time. Waiting a moment and continuing should work; "
                                "this isn't a credits problem.",
                                provider=getattr(_agent_exc, "provider", "") or "",
                                model=_model,
                                code="rate_limited",
                                retry_after=getattr(_agent_exc, "retry_after", None),
                            ) from _agent_exc
                        _stamp_retry_terminal(
                            self._turn_cost, _agent_exc, "provider_recovery_timeout"
                        )
                        raise ProviderOverloadedError(
                            f"{_agent_exc.provider or 'The model provider'} is experiencing an "
                            "incident and didn't recover in time.",
                            provider=getattr(_agent_exc, "provider", "") or "",
                            model=_model,
                        ) from _agent_exc

                    # A model that takes no image input refuses every request
                    # carrying a render-check screenshot or an image
                    # `read_image` loaded, and the request is rebuilt from
                    # history, so a plain resend fails the same way. Those
                    # images are anton's own additions: drop them, keep the
                    # text beside them, and send the request once more within
                    # this turn, with no recovery note, since the agent did
                    # nothing wrong. A model that takes images refuses a
                    # corrupt file too, so the tool images go first, and the
                    # screenshots go only on a refusal that finds no tool
                    # image left to drop. Each kind is dropped at most once
                    # per turn, so this resends at most twice. Before the
                    # count below, which is for resends of an unchanged
                    # request. Sealed first, as every resend here is. Checks
                    # and `read_image` keep sending images until a request
                    # goes through without them (above). An image refusal
                    # after a drop shows the dropped images were not the
                    # cause, so nothing confirms that drop after it. The one
                    # exception is a refusal after a tool-image drop that
                    # still finds screenshots: the screenshots go too, and
                    # the request that then goes through confirms both.
                    if is_image_refusal(_agent_exc):
                        self._seal_dangling_tool_uses("interrupted by error")
                        _tool_images = 0 if _tool_images_dropped else self._drop_refused_tool_images()
                        _screens = (
                            0 if (_tool_images or _screenshots_dropped)
                            else self._drop_render_screenshots()
                        )
                        if _tool_images:
                            _screenshot_drop_unconfirmed = False
                            _tool_images_dropped = _tool_image_drop_unconfirmed = True
                        elif _screens:
                            _screenshots_dropped = _screenshot_drop_unconfirmed = True
                        else:
                            _screenshot_drop_unconfirmed = _tool_image_drop_unconfirmed = False
                        if _screens or _tool_images:
                            logger.info(
                                "the model refused a request with images; sending it "
                                "again without %d render-check screenshot(s) and %d "
                                "other tool image(s)",
                                _screens, _tool_images,
                            )
                            continue

                    _retry_count += 1
                    # Anthropic's API rejects any history where the
                    # message after a `tool_use` lacks matching
                    # `tool_result` blocks. If `_stream_and_handle_tools`
                    # raised AFTER the assistant's tool_use was
                    # appended but BEFORE the dispatcher could add the
                    # tool_result (e.g. an HTTP error inside the LLM
                    # call), the next history entry MUST start with
                    # tool_result blocks for those orphan ids — otherwise
                    # the auto-retry below sends a malformed history
                    # and we get the same 400 forever.
                    self._seal_dangling_tool_uses("interrupted by error")

                    # A permanent rejection of content already in history
                    # (ENG-1992 shape, ENG-2689 size). The request is rebuilt
                    # from the SAME stored history on every attempt, so it is
                    # byte-identical each time and fails identically each time
                    # — the provider's own docstring says so. Retrying it spent
                    # four full requests on a refusal that was permanent by
                    # construction, injected a "diagnose and fix the issue"
                    # note the model cannot act on, and delayed by ~34s the
                    # repair that actually unsticks the conversation.
                    #
                    # Raised HERE, after the seal above, rather than with the
                    # other early-raise types at the top of this handler: the
                    # failure can land mid-tool-round, and a dangling tool_use
                    # left in history would 400 the NEXT turn too — turning a
                    # repairable conversation into a differently-broken one.
                    if isinstance(_agent_exc, ContentValidationError):
                        # Remove the poison before giving up, so the NEXT turn
                        # isn't refused for the same content. Without this the
                        # turn dies and the conversation dies with it.
                        _removed = self._strip_image_blocks_from_history()
                        if _removed:
                            logger.info(
                                "content rejected permanently — stripped %d image "
                                "block(s) from history so the conversation can continue",
                                _removed,
                            )
                            # Save it NOW. The turn-end `_persist_history()` is
                            # below this raise and never runs, and `close()`
                            # does not save either — so without this the repair
                            # lives only in memory and `/resume` reloads the
                            # original image and repeats the refusal forever
                            # (review of #484). Failure-safe: this runs on the
                            # error path, where an escape would turn a handled
                            # failure into a dead turn.
                            try:
                                self._persist_history()
                            except Exception:  # pragma: no cover - defensive
                                logger.warning(
                                    "could not persist the repaired history; a "
                                    "resumed session may resend the rejected image",
                                    exc_info=True,
                                )
                        _stamp_retry_terminal(
                            self._turn_cost, _agent_exc, "content_rejected"
                        )
                        raise

                    # A request the provider refuses outright: a setting the
                    # model does not accept, or a prompt its policy blocks. The
                    # re-send below would be identical and fail identically.
                    # The explain call after the re-sends sends no tools, so
                    # for a refused effort it can pass, and its prose would
                    # end the turn as the answer with no error shown. So the
                    # turn ends here and the host shows the error. After the
                    # seal, as for the content rejection.
                    if isinstance(_agent_exc, RequestRefusedError):
                        _stamp_retry_terminal(
                            self._turn_cost, _agent_exc, "request_refused"
                        )
                        raise

                    # A model call sent nothing for its whole deadline. A
                    # re-send, the recovery note's retry or the wrap-up call
                    # would each wait out another deadline against the same
                    # silent provider, and the latch fails them anyway. So the
                    # turn ends here and the host shows its no-response card.
                    # After the seal, as for the refusal above.
                    if isinstance(_agent_exc, ModelCallTimeoutError):
                        _stamp_retry_terminal(
                            self._turn_cost, _agent_exc, "model_call_timeout"
                        )
                        raise

                    if _retry_count <= _max_auto_retries:
                        # Inject the error into history and let the LLM try to
                        # recover. A TransientProviderError reaching here is a
                        # request-time provider blip (5xx / rate-limit / dropped
                        # connection) — NOT the model's fault, so don't tell it to
                        # "adjust your approach" (that misattributes the failure
                        # and can degrade the next attempt during an incident);
                        # just note it was transient and continue as planned (ENG-673).
                        if isinstance(_agent_exc, TransientProviderError):
                            recovery_note = (
                                f"{ANTON_NOTE} A temporary provider error interrupted execution: {_agent_exc}\n\n"
                                "This was a transient service issue, not a problem with your approach — "
                                "continue the task as planned."
                            )
                        else:
                            recovery_note = (
                                f"{ANTON_NOTE} An error interrupted execution: {_agent_exc}\n\n"
                                "If you can diagnose and fix the issue, continue working on the task. "
                                "Adjust your approach to avoid the same error. "
                                "If this is unrecoverable, summarize what you accomplished and suggest next steps."
                            )
                        self._append_history({"role": "user", "content": recovery_note})
                        # Continue the while loop — _stream_and_handle_tools will be called
                        # again with the error context now in history
                        continue
                    else:
                        # A transient that outlasted the COUNT budget is the
                        # same product event as one that outlasted the TIME
                        # budget on the backoff path above: the provider is
                        # unreachable and the user needs the provider_overloaded
                        # card — with Retry, and the MindsHub failover nudge for
                        # BYOK — not prose (ENG-1361).
                        #
                        # Before this, the count path had NO exit that produced
                        # a card: it asked the model to explain the outage, a
                        # call that needs the very provider that is failing, and
                        # when that call failed too the turn ended as "An
                        # unexpected error occurred: <our own message>. Please
                        # try again or rephrase your request." Rephrasing cannot
                        # reach an unreachable provider, and users followed the
                        # advice — the incident this ticket came from shows the
                        # user retyping the same request, then leaving.
                        #
                        # Raised BEFORE the SYSTEM message is appended below:
                        # appending first would leave "The task has failed N
                        # times" dangling in a history the next turn replays.
                        #
                        # KNOWINGLY DEFERRED: this is scoped on the exception
                        # TYPE, so it also sweeps in the `bad_response` codes
                        # (`empty_response`, `truncated_stream`) — which anton
                        # classifies as "a weak incident signal and a STRONG
                        # broken/misconfigured-endpoint signal", and which
                        # therefore inherit a card whose primary action is
                        # Retry (and, in the CLI, a prompt defaulting to
                        # `retry` rather than `setup`). For a wrong base URL
                        # that is the wrong steer. It is not a regression — the
                        # prose this replaces also said "try again in a moment"
                        # — and the signal is genuinely ambiguous by the
                        # classifier's own wording, so it is left alone rather
                        # than guessed at. `provider_failure_kind=bad_response`
                        # (added by this change) is what will size the
                        # population; routing it is ENG-2264.
                        if isinstance(_agent_exc, TransientProviderError):
                            _stamp_retry_terminal(
                                self._turn_cost, _agent_exc, "request_attempt_limit"
                            )
                            # NO rate-limit special case here, deliberately.
                            # A 429 reaching the COUNT path is by definition one
                            # `classify_transient` could NOT confirm was a
                            # velocity limit (`session_backoff=velocity_confirmed`),
                            # and its docstring names that exact population: a
                            # daily quota in a dialect the string-exact billing
                            # guards miss (Gemini's RESOURCE_EXHAUSTED) "would
                            # otherwise spend the whole budget waiting out a
                            # daily quota that resets at midnight — then be told
                            # it is not a credits problem." Promising "waiting
                            # should work" and denying a credits problem is
                            # precisely that mis-report, on precisely that
                            # population. It also buys nothing: an unconfirmed
                            # 429 carries `retry_after=None` (same line), so the
                            # rate_limited card has no interval to time-gate its
                            # Retry with. The generic branch below is honest —
                            # anton's own typed message, no claim either way.
                            raise self._attempt_limit_error(
                                _agent_exc, _retry_count
                            ) from _agent_exc
                        # Exhausted retries — stop and summarize for the user.
                        # Mark the terminal: the apology below is yielded as
                        # ordinary text and nothing is in flight when the
                        # finally runs, so without this the turn reported
                        # "completed" — undercounting the most common failure
                        # mode in any error-rate query (#309 review).
                        #
                        # Still reached by NON-transient failures (a 400, a tool
                        # crash), which keep the summarize-and-explain behaviour:
                        # for those the model genuinely can say something useful,
                        # and there is no card to route them to.
                        _stamp_retry_terminal(
                            self._turn_cost, _agent_exc, "request_attempt_limit"
                        )
                        if self._turn_cost is not None:
                            self._turn_cost.ended_by = "retry_exhausted"
                            # Same exception the SYSTEM message below shows the
                            # model and the user; it just never reached
                            # telemetry (ENG-1689).
                            self._turn_cost.error_type = _safe_error_type(_agent_exc)
                        self._append_history(
                            {
                                "role": "user",
                                "content": (
                                    f"{ANTON_NOTE} The task has failed {_retry_count} times. Latest error: {_agent_exc}\n\n"
                                    "Stop retrying. Please:\n"
                                    "1. Summarize what you accomplished so far.\n"
                                    "2. Explain what went wrong in plain language.\n"
                                    "3. Suggest next steps — but only ones that follow from the "
                                    "error above. Do NOT suggest rephrasing or simplifying the "
                                    "request unless the error was actually about what was asked; "
                                    "for an infrastructure or provider failure, say plainly that "
                                    "retrying later is the remedy.\n"
                                    "Be concise and helpful."
                                ),
                            }
                        )
                        try:
                            self._validate_history_for_provider(self._history)
                            # ...with_recovery, not the raw call: a history too
                            # long to SUMMARIZE is the one overflow where
                            # shrinking it is exactly the remedy, and this is
                            # the only plan_stream site that lacked it. Without
                            # it a ContextOverflowError here propagates to a
                            # card-less generic "An unexpected error occurred."
                            # — strictly less than the prose it replaced, and on
                            # the one failure whose fix anton can perform
                            # itself. A fourth consecutive overflow still
                            # propagates (ENG-1361 review).
                            async for event in self.plan_stream_with_recovery(
                                system=await self._build_system_prompt(user_msg_str),
                                # This call wants the compaction, NOT the
                                # session's web tools: the prompt above says
                                # "Stop retrying" and asks for an explanation,
                                # and it embeds the raw error text. Leaving them
                                # on would both contradict the instruction and
                                # let a provider-side search carry paths or user
                                # content out of that error (#433 review).
                                allow_native_web_tools=False,
                            ):
                                if isinstance(event, StreamTextDelta):
                                    assistant_text_parts.append(event.text)
                                yield event
                        except Exception as e:
                            # The explain call failed too, so the turn fails with
                            # its error and the host maps it: curated types to
                            # their cards where one exists, auth refusals to
                            # the reconnect card, and anything else to the
                            # host's own redacted copy — cowork-server's "An
                            # unexpected error occurred.", the CLI's
                            # setup/retry prompt.
                            #
                            # Never stream the exception as prose. Its message
                            # can be anything: a provider's raw response body,
                            # a file path, an internal detail. As prose it
                            # skips the host's redaction, is saved as the
                            # turn's reply, and is replayed to the model on
                            # every later turn. Raising is default-safe: a type
                            # outside the curated allowlist gets generic copy
                            # rather than leaking.
                            #
                            # Telemetry keeps the retry_exhausted terminal
                            # stamped above, with the error that exhausted the
                            # retries. A curated or auth failure is booked as
                            # "error", since it names its own cause.
                            if not isinstance(e, CURATED_PROVIDER_ERRORS) and not _is_provider_auth_error(e):
                                _booked_exc = e
                            raise
                        break
            if not self._cancel_event.is_set():
                page_lines = self._unverified_page_lines()
                if page_lines:
                    if _replacement_pending:
                        # Not the replacement answer: without this a consumer
                        # drops the answer the user read for these lines.
                        yield StreamTaskProgress(phase="handback", message="")
                    text = "\n".join(page_lines)
                    if any(part.strip() for part in assistant_text_parts):
                        # A paragraph of its own, since the reply before it
                        # may end without a line break.
                        text = "\n\n" + text
                    assistant_text_parts.append(text)
                    yield StreamTextDelta(text=text)
                    self._append_history({"role": "assistant", "content": text})
        except BaseException as _e:
            # Capture, don't classify — the finally needs to know whether THIS
            # turn failed, rather than asking the interpreter what the thread
            # happens to be handling (#309 review). Covers GeneratorExit and
            # CancelledError too, both BaseException, both real turn endings.
            _turn_exc = None if _e is _booked_exc else _e
            _turn_raised = True
            raise
        finally:
            # A cancelled turn drops the failed cells the cerebellum buffered,
            # so neither this turn's flush nor the next one learns from a turn
            # the person backed out of. Same cancel test the books use below.
            if isinstance(_turn_exc, (GeneratorExit, asyncio.CancelledError)) or (
                getattr(self, "_cancel_event", None) and self._cancel_event.is_set()
            ):
                cerebellum = getattr(self, "_cerebellum", None)
                if cerebellum is not None:
                    cerebellum.reset()
            # Closed before the books, with no await in between, so work that
            # outlives the turn (memory consolidation, a late finalizer) can
            # neither keep a host's wait line alive nor latch a deadline.
            # Disarmed too, so the tasks started below see no tracker and
            # cannot reach the next turn's on this session.
            _turn_calls.close()
            try:
                disarm_turn_tracker(_calls_token)
            except ValueError:
                # Cross-context finalizer of an abandoned turn: the ContextVar
                # copy dies with that task, and the newer turn keeps its own.
                pass
            with contextlib.suppress(ValueError):
                disarm_turn_images(_images_token)
            with contextlib.suppress(ValueError):
                disarm_turn_videos(_videos_token)
            with contextlib.suppress(ValueError):
                disarm_turn_audio(_audio_token)
            if _bridge_token is not None:
                with contextlib.suppress(ValueError):
                    disarm_tool_bridge(_bridge_token)
            self._close_tool_bridge_nowait()
            if self._active_explainability is not None:
                self._active_explainability.finalize(
                    "".join(assistant_text_parts)[:2000]
                )
            # Emit BEFORE reset_trace_context: on an abandoned generator the
            # finalizer runs in a copied context, where resetting a token
            # created elsewhere raises ValueError — which used to abort this
            # finally and drop the turn's books entirely (#309 review). The
            # guard passes the books this turn opened so a late finalizer
            # can't close a newer turn's.
            self._emit_turn_cost(expected=_turn_cost_books, exc=_turn_exc)
            # The browser is tidied (by the cloud turn, else close()) only after
            # a turn that completed and used it; a cancelled, failed, paused or
            # limit-stopped one leaves it as it is.
            browser = self._browser_state
            self._tidy_browser = bool(
                browser is not None and browser.used and not _turn_raised
                and _turn_cost_books.ended_by == "completed"
            )
            self._site_lessons_job = None
            if browser is not None:
                # A Stop raises into the turn, and its wasted steps are worth
                # the most: it learns, and starts the writer here, since the
                # end-of-turn work below never runs for it.
                stopped = isinstance(_turn_exc, (GeneratorExit, asyncio.CancelledError))
                self._site_lessons_job = self._lesson_job(browser, raised=_turn_raised and not stopped)
                browser.used = False
                if stopped:
                    self._schedule_site_lessons(_turn_trace)
            if _turn_raised and usage_log_enabled():
                # A turn that raised starts no end-of-turn work, so it is done now.
                log_background_done(_turn_trace)
            try:
                reset_trace_context(_trace_token)
            except ValueError:
                # Cross-context finalizer — the ContextVar copy dies with the
                # task anyway, so there is nothing to restore.
                pass

        usage_log = usage_log_enabled()
        # The passes keep no handle on the tasks they start, and nothing else can
        # start one before the `finally` below: no await in between.
        before = asyncio.all_tasks() if usage_log else set()
        try:
            # Log assistant response to episodic memory
            if self._episodic is not None and assistant_text_parts:
                self._episodic.log_turn(
                    self._turn_count + 1,
                    "assistant",
                    "".join(assistant_text_parts)[:2000],
                )

            self._turn_count += 1
            self._persist_history()
            self._start_background_work(user_input, _turn_trace)
        finally:
            if usage_log:
                # Also when a step above failed: the turn already wrote its turn_cost line.
                marker = asyncio.create_task(
                    _log_background_done_after(asyncio.all_tasks() - before, _turn_trace)
                )
                _BACKGROUND_MARKERS.add(marker)
                marker.add_done_callback(_BACKGROUND_MARKERS.discard)

        # The models that answered, so a host can name the one behind a router (ENG-5543).
        if _turn_cost_books.served_calls and _turn_cost_books.ended_by not in ("cancelled", "error"):
            yield StreamServedModels(calls=tuple(_turn_cost_books.served_calls))
        # The books are closed, so ended_by is final. A clean exit can still book
        # "cancelled" (the CLI's cancel flag); that is a Stop, not a hand-back.
        if _turn_cost_books.ended_by not in ("completed", "cancelled", "error"):
            yield StreamTurnEnded(ended_by=_turn_cost_books.ended_by)

    def _lesson_job(self, browser, *, raised: bool) -> LessonJob | None:
        """What the site lessons writer needs from this turn, and a clean step
        log for the next one. Every ending learns but a turn that failed."""
        steps = getattr(browser, "step_log", None)
        if steps is None:
            return None
        job = None
        config = getattr(browser, "site_lessons", None)
        if browser.used and steps and config is not None and not raised:
            job = LessonJob(
                steps=list(steps), user_texts=user_texts(self._history, _NOTE_PREFIXES, _COMPACTED_MARKER), config=config,
                run_inputs=list(browser.run_inputs),
            )
        steps.clear()
        browser.lesson_sites_shown.clear()
        browser.run_inputs.clear()
        return job

    def _start_background_work(self, user_input: str | list[dict], trace: TraceContext) -> None:
        """Schedule the end-of-turn memory passes of the turn `trace` names; none blocks the reply."""
        # Identity extraction (Default Mode Network — every 5 turns)
        if self._background_memory_active:
            if self._turn_count % 5 == 0 and isinstance(user_input, str):
                if self._episodic:
                    user_messages =[
                        ep.content
                        for ep in self._episodic.get_conversation()
                        if ep.role == "user"
                    ]
                    messages_str = "\n\n".join(user_messages[-5:])
                else:
                    messages_str = user_input

                self._spawn_background(self._cortex.maybe_update_identity(messages_str), trace)
            # Periodic memory vacuum (Systems Consolidation). Its compaction
            # task is started inside, so it runs in the background context.
            self._background_context(trace).run(self._cortex.maybe_vacuum)

        # Cerebellar consolidation — same fire-and-forget contract as
        # the non-streaming turn. Lets the user-facing stream finish
        # immediately while supervised error learning runs in the background.
        self._schedule_cerebellum_flush(trace)
        self._schedule_acc_flush()
        self._schedule_site_lessons(trace)

    def _schedule_site_lessons(self, trace: TraceContext | None) -> None:
        """Start the site lessons writer for the turn's job. Site lessons have
        their own setting, apart from memory."""
        job, self._site_lessons_job = self._site_lessons_job, None
        if job is None or not job.config.write:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            # An abandoned turn finalized with no loop: learning is best-effort.
            logger.info("site lessons skipped: no event loop")
            return
        self._spawn_background(write_site_lessons(job, FileLessonStorage(job.config.dir), self._llm), trace)

    def _turn_max_tokens(self) -> int:
        """Output-token budget the turn's planning calls actually run with.

        `looks_truncated` compares output tokens against the budget the call
        was given. The main loop never passes ``max_tokens``, so that is the
        client's streamed-call budget for the planning role, which follows the
        reasoning effort.
        """
        return client_stream_budget(self._llm, "planning", default=self._client_max_tokens())

    def _client_max_tokens(self) -> int:
        """The client's own ceiling for non-streamed calls.

        Falls back to LLMClient's default when the client doesn't expose one
        (mocks, exotic hosts).
        """
        budget = getattr(self._llm, "max_tokens", None)
        return budget if isinstance(budget, int) and budget > 0 else 8192

    def _needs_truncation_recovery(self, llm_response: LLMResponse) -> bool:
        """True when the round burned its output budget without finishing.

        The condition, in one place because the tool loop asks it twice — once
        before the loop and once per continuation round — and the two copies
        drifting apart is a live failure mode, not a hypothetical: the first
        version of the cut-open-tool-call rule landed on the pre-loop copy only,
        which left every round after the first tool call dispatching half a call.

        A tool call exempts the round only when it is intact; see
        `usable_tool_call`.
        """
        return looks_truncated(
            llm_response, self._turn_max_tokens()
        ) and not usable_tool_call(llm_response)

    async def _recover_truncated_stream(
        self,
        llm_response: LLMResponse,
        *,
        system: str,
        tools: list[dict] | None,
    ) -> AsyncIterator[StreamEvent]:
        """Retry a response that burned its output budget without finishing.

        ``llm_response`` hit ``max_tokens`` without producing a usable tool
        call — detected by token count (`looks_truncated`) rather than relying
        on ``stop_reason``. The gateway *used to* report a normal stop at the cap
        (ENG-1082), which is what kept this recovery dead for every hosted user
        (ENG-1042); it was fixed 2026-08-03 and now reports ``"length"``. The
        token gate stays: it is the half that cannot regress upstream.

        The retry always CHANGES the call — an identical re-issue dies
        identically (measured: three unchanged retries 14 minutes apart,
        all silent):

        - the output budget is raised for this one call, up to the streamed-call
          ceiling; at the ceiling only the nudge changes, and
        - a corrective nudge is injected into history, matching how the round
          died — "continue where you left off" when partial text arrived,
          "answer now, deliberate less" when the whole budget went to internal
          reasoning, "re-issue that call with smaller arguments" when the cut
          landed inside a tool call's arguments.

        If the retry also comes back truncated with nothing visible, a
        failure notice is shown to the user (and recorded in history) —
        the turn must never end silently. The retry's ``StreamComplete``
        is withheld until after that decision so the notice text lands
        inside the message, then re-yielded for the caller to capture.
        """
        budget = self._turn_max_tokens()
        silent = not (llm_response.content or "").strip()
        # A damaged call is not re-appended to history: the arguments are
        # unfinished, so the only useful instruction is "make that call again",
        # which the nudge carries.
        cut_tool_call = bool(llm_response.tool_calls)
        # Every call in this round is discarded, not just the damaged one — the
        # retry replaces the whole response, so none of them is ever dispatched.
        # Their UI steps opened as the arguments streamed, so each has to be
        # closed here, before the retry opens steps of its own.
        for tc in llm_response.tool_calls:
            for event in _discarded_tool_call_events(tc):
                yield event
        # A round can lose both halves at once: paragraphs already streamed to
        # the user, and then a tool call cut open. Both instructions have to
        # travel, or the retry rewrites the text it was supposed to continue and
        # history ends up holding two copies of the same answer.
        if cut_tool_call and not silent:
            nudge = _TRUNCATED_TEXT_AND_TOOL_CALL_NUDGE
        elif cut_tool_call:
            nudge = _TRUNCATED_TOOL_CALL_NUDGE
        elif silent:
            nudge = _TRUNCATED_SILENT_NUDGE
        else:
            nudge = _TRUNCATED_CONTINUE_NUDGE
        # Empty-content appends are no-ops inside _append_history, so the
        # silent variant only records the nudge.
        self._append_history(
            {"role": "assistant", "content": llm_response.content or ""}
        )
        self._append_history({"role": "user", "content": nudge})
        bigger = retry_budget(budget)
        logger.warning(
            "Response truncated at the output budget without a usable tool call "
            "(output_tokens=%s, budget=%s, stop_reason=%s, silent=%s, "
            "cut_tool_call=%s) — retrying once %s max_tokens=%s",
            llm_response.usage.output_tokens,
            budget,
            llm_response.stop_reason,
            silent,
            cut_tool_call,
            "with" if bigger > budget else "at the same",
            bigger,
        )

        retry: StreamComplete | None = None
        # The retry can think as long as the first try did. Hosts render this
        # phase as the live status line, and the note keeps it there once their
        # own still-working ticks take over.
        yield StreamTaskProgress(phase=MODEL_WAIT_PHASE, message=TRUNCATION_RETRY_NOTE)
        async for event in self.plan_stream_with_recovery(
            system=system,
            tools=tools,
            max_tokens=bigger,
            wait_note=TRUNCATION_RETRY_NOTE,
        ):
            if isinstance(event, StreamComplete):
                retry = event
                continue  # withheld — re-yielded below, after the failure check
            yield event

        if retry is None:
            return

        retried = retry.response
        if (
            not retried.tool_calls
            and not (retried.content or "").strip()
            and looks_truncated(retried, bigger)
        ):
            logger.error(
                "Truncation retry also burned its whole budget with no "
                "visible output (output_tokens=%s, retry_budget=%s) — "
                "surfacing failure to the user",
                retried.usage.output_tokens,
                bigger,
            )
            self._append_history(
                {"role": "assistant", "content": _TRUNCATION_FAILURE_NOTICE}
            )
            # Same reason `_stream_handback_diagnosis` announces itself: this
            # notice is an explanation, not the replacement a pending
            # continuation boundary promised, and a consumer that took it for
            # one would drop the answer already read.
            yield StreamTaskProgress(phase="handback", message="")
            yield StreamTextDelta(text=_TRUNCATION_FAILURE_NOTICE)
        yield retry

    async def _compact_proactively(self, usage: Usage) -> AsyncIterator[StreamEvent]:
        """Compact history when the last call's prompt was large.

        Stops for the turn after `_MAX_COMPACTION_FAILURES` failures. After any
        attempt, waits `_COMPACTION_COOLDOWN_ROUNDS` tool rounds before the next one.
        """
        if self._compaction_failures_this_turn >= _MAX_COMPACTION_FAILURES:
            return
        if (
            self._last_compaction_round is not None
            and self._turn_tool_rounds - self._last_compaction_round < _COMPACTION_COOLDOWN_ROUNDS
        ):
            return
        cap = self._context_compaction_max_tokens
        if not (
            usage.context_pressure > self._context_pressure_threshold
            or (cap > 0 and usage.context_tokens >= cap)
        ):
            return
        compacted = await self._summarize_history()
        self._compact_scratchpads()
        self._last_compaction_round = self._turn_tool_rounds
        if compacted:
            self._compacted_this_turn = True
            yield StreamContextCompacted(
                message="Context was getting long — older history has been summarized."
            )
        elif compacted is False:
            self._compaction_failures_this_turn += 1

    async def _stream_and_handle_tools(
        self, user_message: str = ""
    ) -> AsyncIterator[StreamEvent]:
        """Stream one LLM call, handle tool loops, yield all events."""
        await self._settle_image_offer()
        tools = self._build_tools()
        system = await self._build_system_prompt(user_message)

        response: StreamComplete | None = None

        async for event in self.plan_stream_with_recovery(system=system, tools=tools):
            yield event
            if isinstance(event, StreamComplete):
                response = event

        if response is None:
            return

        llm_response = response.response

        if self._needs_truncation_recovery(llm_response):
            response = None
            async for event in self._recover_truncated_stream(
                llm_response, system=system, tools=tools
            ):
                yield event
                if isinstance(event, StreamComplete):
                    response = event

            if response is None:
                return
            llm_response = response.response

        async for event in self._compact_proactively(llm_response.usage):
            yield event

        # Tool-call loop with circuit breaker, wrapped in a completion
        # verification outer loop that can restart the tool loop if the
        # task isn't actually done yet.
        _max_rounds_hit = False
        # Set when the per-turn spend ceiling stopped the turn (ENG-1286). Like
        # `_max_rounds_hit` it also suppresses verification: the turn is already
        # ending on an honest "I stopped, shall I continue?", and a verdict call
        # would both cost more of the budget we just declared spent and risk
        # forcing a continuation past it.
        _spend_ceiling_hit = False
        # Set when the turn's time limit stopped it. Suppresses verification for
        # the same reason as the two above.
        _time_limit_hit = False
        # Set when a tool call was not run because the time limit had passed.
        _time_limit_refused_calls = False
        # Set per verification-loop iteration (see below): tells the post-loop
        # fallback the current reply is already in history, so it must not append
        # it a second time (ENG-1155 double-append).
        _reply_persisted = False
        # Rounds carried into the next verification-loop pass by a round taken
        # for added user text, so the verifier gate still sees them.
        _carried_rounds = 0
        _carried_substantive_rounds = 0
        _carried_made_page = False
        _carried_artifact_calls = 0
        _carried_verified_artifacts = 0
        _carried_had_held_write = False

        while True:  # Completion verification loop
            # Per-iteration, NOT per-turn: the flag means "the reply currently in
            # `llm_response` is already in history". A continuation replaces
            # `llm_response`, so a stale True would make the post-loop fallback
            # skip a reply that was never persisted — dropping the answer the
            # user just read on any INCOMPLETE turn whose continuation needs no
            # tools (attempt_rounds stays 0, so the loop breaks at the gate
            # below before the append).
            _reply_persisted = False
            # This attempt's rounds alone, for the verifier gate below. A round
            # taken for added user text continues the same attempt.
            attempt_rounds = _carried_rounds
            _carried_rounds = 0
            attempt_substantive_rounds = _carried_substantive_rounds
            _carried_substantive_rounds = 0
            attempt_made_page = _carried_made_page
            _carried_made_page = False
            attempt_artifact_calls = _carried_artifact_calls
            _carried_artifact_calls = 0
            attempt_verified_artifacts = _carried_verified_artifacts
            _carried_verified_artifacts = 0
            attempt_had_held_write = _carried_had_held_write
            _carried_had_held_write = False
            attempt_had_error = False
            error_streak: dict[str, int] = {}
            resilience_nudged: set[str] = set()
            idle_scratchpad_rounds = 0

            while llm_response.tool_calls:
                # Only the last round's refusals count: an earlier one was asked
                # about by the per-round check, or the turn ran on past it.
                _time_limit_refused_calls = False
                self._turn_tool_rounds += 1
                attempt_rounds += 1
                if any(tc.name != "recall_skill" for tc in llm_response.tool_calls):
                    attempt_substantive_rounds += 1
                # The configured cap plus whatever "Keep going" answers have
                # added this turn. There is no silent extension: the user's
                # step limit is the step limit.
                effective_round_cap = self._max_tool_rounds + self._round_cap_continued_rounds
                if self._turn_tool_rounds > effective_round_cap and self._max_tool_rounds > 0:
                    agen = self._ask_to_continue_past_limit("round_cap", user_message)
                    try:
                        async for _kind, _payload in agen:
                            if _kind == "event":
                                yield _payload
                    finally:
                        await agen.aclose()
                    # A grant raised `_round_cap_continued_rounds`; re-read it
                    # rather than repeating `_grant_limit`'s arithmetic here.
                    effective_round_cap = (
                        self._max_tool_rounds + self._round_cap_continued_rounds
                    )
                # Counted before the cap check so a capped turn reports the
                # cap, not cap+1.
                if self._turn_cost is not None and self._turn_tool_rounds <= effective_round_cap:
                    self._turn_cost.rounds += 1
                if self._turn_tool_rounds > effective_round_cap:
                    _max_rounds_hit = True
                    if self._turn_cost is not None:
                        self._turn_cost.ended_by = "round_cap"
                    self._acc_observe(
                        "cap_exhausted",
                        {"cap": effective_round_cap, "configured_cap": self._max_tool_rounds},
                        severity=9,
                        round_idx=self._turn_tool_rounds,
                    )
                    self._append_history(
                        {"role": "assistant", "content": llm_response.content or ""}
                    )
                    self._append_history(
                        {
                            "role": "user",
                            "content": (
                                f"{ANTON_NOTE} You have used {effective_round_cap} tool-call rounds on this turn. "
                                "Pause here. Summarize what you have accomplished so far and what remains. "
                                "If you believe you are on a good track and can finish the task with more steps, "
                                "tell the user and ask if they'd like you to continue. "
                                f"{_NO_GUESS_AT_LIMIT} "
                                "Do NOT retry automatically — wait for the user's response. "
                                + _limit_handback_clause(self._limit_reached("round_cap"))
                                + _HANDBACK_NOT_USER_CLAUSE
                            ),
                        }
                    )
                    # Fourth hand-back path, same defect as the other three: the
                    # reply above is already in history, so without capturing the
                    # diagnosis the post-loop fallback appends that reply a second
                    # time and the message the user actually read is lost
                    # (ENG-1155 — this site is not named in the ticket, and it is
                    # the highest-traffic one of the four).
                    _reply_persisted = True
                    async for event in self._stream_handback_diagnosis(
                        system=system, label="max-tool-rounds", answered=False,
                        cancels_continuation=self._continuation_pending, limit="round_cap",
                    ):
                        yield event
                    break

                # Spend ceiling (ENG-1286). Checked per round rather than only at
                # the continuation gate: the measured runaway shape is 13-26
                # CONSECUTIVE scratchpad calls inside one tool loop, which reaches
                # the round cap having triggered no continuation at all — a
                # continuation-gate-only check never sees it. Ordered after the
                # round cap so a turn that breaches both still reports
                # `round_cap`, leaving that path's behaviour untouched.
                if self._spend_ceiling_stops_the_tool_loop():
                    # One-time, unconditional extension (ENG-1893): no verdict
                    # exists yet at this point in the loop — the model just
                    # asked for more tools, it hasn't stopped to produce
                    # anything judgeable — so grace here is a single small
                    # window rather than a self-report. Whether it wraps up
                    # inside that window is itself the evidence; if it
                    # hasn't, the second trip below asks same as always.
                    if not self._spend_ceiling_grace_used:
                        self._grant_spend_ceiling_grace()
                    if self._spend_ceiling_stops_the_tool_loop():
                        agen = self._ask_to_continue_past_limit("spend_ceiling", user_message)
                        try:
                            async for _kind, _payload in agen:
                                if _kind == "event":
                                    yield _payload
                        finally:
                            await agen.aclose()
                    if self._spend_ceiling_stops_the_tool_loop():
                        _spend_ceiling_hit = True
                        if self._turn_cost is not None:
                            self._turn_cost.ended_by = "spend_ceiling"
                        logger.info(
                            "spend ceiling reached: tokens=%d ceiling=%d gate=%d "
                            "tool_round=%d continuation=%d — pausing to ask the user",
                            self._turn_cost.total_tokens if self._turn_cost else 0,
                            self._max_turn_tokens, self._spend_ceiling_gate(),
                            self._turn_tool_rounds, self._turn_continuations,
                        )
                        self._append_history(
                            {"role": "assistant", "content": llm_response.content or ""}
                        )
                        self._append_history(
                            {"role": "user", "content": self._spend_ceiling_notice()}
                        )
                        # Same ENG-1155 capture the other four hand-back sites need:
                        # the reply above is already in history, so without this the
                        # post-loop fallback appends it again and the message the user
                        # actually read is lost.
                        _reply_persisted = True
                        yield StreamTaskProgress(
                            phase="analyzing",
                            message="Reached this task's token budget — checking in with you...",
                        )
                        async for event in self._stream_handback_diagnosis(
                            system=system, label="spend-ceiling", answered=False,
                            cancels_continuation=self._continuation_pending, limit="spend_ceiling",
                        ):
                            yield event
                        break

                # Time limit, checked per round like the spend ceiling and after
                # it, so a turn that breaches both still reports the ceiling. A
                # round's own tools and model call run to the end first, so a
                # turn can overrun by one round.
                if self._time_limit_reached():
                    agen = self._ask_to_continue_past_limit("time_limit", user_message)
                    try:
                        async for _kind, _payload in agen:
                            if _kind == "event":
                                yield _payload
                    finally:
                        await agen.aclose()
                    if self._time_limit_reached():
                        _time_limit_hit = True
                        if self._turn_cost is not None:
                            self._turn_cost.ended_by = "time_limit"
                        self._append_history(
                            {"role": "assistant", "content": llm_response.content or ""}
                        )
                        self._append_history(
                            {"role": "user", "content": self._time_limit_notice()}
                        )
                        _reply_persisted = True
                        yield StreamTaskProgress(
                            phase="analyzing",
                            message="Reached this task's time limit — checking in with you...",
                        )
                        async for event in self._stream_handback_diagnosis(
                            system=system, label="time-limit", answered=False,
                            cancels_continuation=self._continuation_pending, limit="time_limit",
                        ):
                            yield event
                        break

                # Build assistant message with content blocks
                self._ensure_replayable_calls(llm_response)
                for tc in llm_response.tool_calls:
                    if tc.name == "scratchpad" and isinstance(tc.input, dict):
                        fill_in_scratchpad_action(tc.input)
                assistant_content: list[dict] = []
                if llm_response.content:
                    assistant_content.append(
                        {"type": "text", "text": llm_response.content}
                    )
                for tc in llm_response.tool_calls:
                    assistant_content.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.input,
                        }
                    )
                self._append_history(
                    {"role": "assistant", "content": assistant_content}
                )

                # Process each tool call
                import time as _time

                tool_results: list[dict] = []
                repeated_tools: set[str] = set()
                for tc in llm_response.tool_calls:
                    # Nothing runs after a question nobody answered, whatever the
                    # model sent with it. Refuse before inspecting its arguments.
                    if self._unanswered_question is not None:
                        tool_results.append(_not_run_after_unanswered_question(tc))
                        for event in _discarded_tool_call_events(
                            tc, _NOT_RUN_AFTER_UNANSWERED_QUESTION
                        ):
                            yield event
                        continue
                    # The limit is checked per round, but a round runs its calls
                    # one after another: without this, every cell in the round
                    # would overrun it, past what the turn's key was sized for.
                    if self._time_limit_reached():
                        _time_limit_refused_calls = True
                        tool_results.append(_not_run_past_time_limit(tc))
                        for event in _discarded_tool_call_events(
                            tc, _NOT_RUN_PAST_TIME_LIMIT
                        ):
                            yield event
                        continue

                    # ACC: tool_call emit. Args_summary is intentionally
                    # truncated — the ACC vocabulary documents it as a
                    # summary string, not a full payload. Detectors
                    # don't read args today; this is reserved for a
                    # future `detect_orphaned_tool_call`.
                    self._acc_observe(
                        "tool_call",
                        {"name": tc.name, "args_summary": str(tc.input)[:120]},
                        severity=1,
                        round_idx=self._turn_tool_rounds,
                    )
                    if self._episodic is not None:
                        self._episodic.log_turn(
                            self._turn_count + 1,
                            "tool_call",
                            str(tc.input),
                            tool=tc.name,
                            datasources=_extract_datasources(tc)
                        )

                    # An unfinished tool call is never dispatched. The
                    # truncation gates above catch the common case earlier and
                    # retry the round with a bigger budget; this is the backstop
                    # for every other path — a retry that came back cut too, a
                    # repair with no output cap involved.
                    damaged = damaged_tool_call_result(tc)
                    if damaged is not None:
                        tool_results.append(damaged)
                        for event in _discarded_tool_call_events(tc):
                            yield event
                        continue

                    _tool_t0 = _time.monotonic()
                    # Reset alongside the timer, before ANY branch dispatches:
                    # the tool_completed emit at the bottom of this block is
                    # the first reader that runs for every branch, and every
                    # branch can elicit() (which accumulates the wait). The
                    # reset used to live on the general branch only — correct
                    # while that branch was also the only subtractor, but the
                    # cross-branch emit would have deducted another call's
                    # leftover wait from this one's runtime.
                    self.answer_wait_s = 0.0

                    # The handler's own failure verdict, when it gave one —
                    # drives the error streak instead of text matching
                    # (ENG-1276). None = unmigrated handler → legacy fallback.
                    tool_ok: bool | None = None
                    # ENG-1276 populated this and nothing ever read it; ENG-1492
                    # is what reads it.
                    tool_reason: str = ""
                    # Exception class name when the verdict came from a raise,
                    # "" otherwise, via the same `_safe_error_type` helper
                    # `turn_completed`'s own error_type uses (ENG-1689) — one
                    # definition of "class name only, never raises" for both
                    # events. Kept apart from `tool_reason`, which on the
                    # ToolOutcome path is prose (a traceback line, a handler
                    # message) and so can carry paths and user input — this one
                    # is the only failure detail analytics may see (ENG-1486).
                    _tool_error_type: str = ""
                    # Set by the branch that stops the clock at the moment the
                    # tool finished. None = that branch didn't, so the emit
                    # falls back to reading the clock itself. See the emit.
                    _tool_elapsed: float | None = None
                    try:
                        if tc.name == "scratchpad" and scratchpad_action(tc.input) == "exec":
                            # Inline streaming exec — yields progress events
                            if self._write_gate is not None and self.emitter is not None:
                                # Drained: the approval card prepare may raise
                                # reaches the host only through the emitter,
                                # the way the limit question's does.
                                prep = None
                                agen = self._run_draining(prepare_scratchpad_exec(self, tc.input))
                                try:
                                    async for _kind, _payload in agen:
                                        if _kind == "event":
                                            yield _payload
                                        else:
                                            prep = _payload
                                finally:
                                    await agen.aclose()
                            else:
                                prep = await prepare_scratchpad_exec(self, tc.input)
                            if isinstance(prep, ToolOutcome):
                                result_text = prep.content
                                tool_ok = prep.ok
                                tool_reason = prep.reason
                                # The cell never ran. Its result still closes
                                # the step the host drew from the call, with
                                # the reason as its output. Plain text, not a
                                # cell's JSON, so cowork-server's cell replay
                                # (extract_scratchpad_cells) never reads it as
                                # a cell that ran.
                                yield StreamToolResult(
                                    name=tc.name, action="exec", content=prep.content, id=tc.id,
                                )
                            else:
                                (
                                    pad,
                                    code,
                                    description,
                                    estimated_time,
                                    estimated_seconds,
                                ) = prep
                                yield StreamTaskProgress(
                                    phase="scratchpad_start",
                                    message=description or "Running code",
                                    eta_seconds=estimated_seconds,
                                    id=tc.id,
                                )

                                # The scratchpad observers (the cerebellum)
                                # see this cell on this path too, in the
                                # order handle_scratchpad fires them.
                                await _fire_pre_execute(
                                    self,
                                    preliminary_cell(
                                        code=code,
                                        description=description,
                                        estimated_time=estimated_time,
                                        estimated_seconds=estimated_seconds,
                                    ),
                                )

                                _sp_t0 = _time.monotonic()
                                from anton.core.backends.base import Cell

                                # Snapshot before execute so a post-cell lint
                                # (below) can tell which artifact this cell
                                # actually touched
                                artifact_store = resolve_artifact_store(self)
                                if artifact_store is not None:
                                    await capture_turn_pages(self, artifact_store)
                                before_artifacts = (
                                    await snapshot_cell_artifacts(session=self, store=artifact_store)
                                    if artifact_store is not None
                                    else {}
                                )

                                cell = None
                                user_texts: list[UserText] = []
                                # Only where the message below reaches the user:
                                # turn() has no emitter and drops its events.
                                shows_text = self.offers_user_text and renders_tool_messages(self)
                                # Closed with the turn, so a turn closed at its
                                # own yield closes the pad's stream at once,
                                # and the runtime records the cell it stopped.
                                run = pad.execute_streaming(
                                    code,
                                    description=description,
                                    estimated_time=estimated_time,
                                    estimated_seconds=estimated_seconds,
                                    **({"user_text": True} if shows_text else {}),
                                )
                                try:
                                    async for item in run:
                                        if self._cancel_event.is_set():
                                            await pad.cancel()
                                            break
                                        if self.emitter is not None:
                                            while not self.emitter.empty():
                                                yield self.emitter.get_nowait()
                                        if isinstance(item, str):
                                            yield StreamTaskProgress(
                                                phase="scratchpad", message=scrub_output(item), id=tc.id,
                                            )
                                        elif isinstance(item, UserText):
                                            user_texts.append(item)
                                        elif isinstance(item, StreamWebSources):
                                            # What the cell's web_search() found,
                                            # under this cell's step (ENG-6076).
                                            yield replace(item, tool_use_id=tc.id)
                                        elif isinstance(item, Cell):
                                            cell = item
                                finally:
                                    await run.aclose()
                                if self.emitter is not None:
                                    while not self.emitter.empty():
                                        yield self.emitter.get_nowait()
                                user_texts = merge_user_texts(user_texts)
                                _sp_elapsed = _time.monotonic() - _sp_t0
                                yield StreamTaskProgress(
                                    phase="scratchpad_done",
                                    message=description or "Done",
                                    eta_seconds=_sp_elapsed,
                                    id=tc.id,
                                )
                                result_text = (
                                    format_cell_result(cell, shown_to_user=shown_note(
                                        user_texts, failed=bool((cell.error or "").strip()),
                                    ))
                                    if cell
                                    else "No result produced."
                                )
                                if cell is not None and artifact_store is not None:
                                    # handle_scratchpad's exec branch runs
                                    # this same check; this inline path is the
                                    # one the streaming product actually
                                    # takes, so it needs its own call.
                                    if self.emitter is not None:
                                        # Drained: the card a live app's
                                        # relaunch raises reaches the host
                                        # only through the emitter, as
                                        # prepare's card does above.
                                        lint = None
                                        agen = self._run_draining(check_cell_artifacts(
                                            self, store=artifact_store, before=before_artifacts,
                                            cell_error=(cell.error or ""),
                                        ))
                                        try:
                                            async for _kind, _payload in agen:
                                                if _kind == "event":
                                                    yield _payload
                                                else:
                                                    lint = _payload
                                        finally:
                                            await agen.aclose()
                                    else:
                                        lint = await check_cell_artifacts(
                                            self, store=artifact_store, before=before_artifacts,
                                            cell_error=(cell.error or ""),
                                        )
                                    result_text = cell_content_with_lint(
                                        result_text, lint,
                                        cell_ok=not (cell.error or "").strip(),
                                    )
                                # The runtime's verdict, not a text guess: a
                                # cell with a raised error/timeout/kill failed;
                                # stderr-only output (warnings) is not a
                                # failure for streak purposes. A cancelled
                                # exec (cell is None) stays None — neither
                                # success nor failure (ENG-1276).
                                if cell is not None:
                                    tool_ok = not (cell.error or "").strip()
                                    # Same source `tool_handlers` uses for its
                                    # ToolOutcome, and the runtime's own
                                    # output rather than anything the model
                                    # wrote.
                                    tool_reason = cell_failure_reason(cell.error)
                                if cell is not None:
                                    self._record_cell_explainability(
                                        pad_name=tc.input.get("name", ""),
                                        description=description,
                                        cell=cell,
                                    )
                                    await _fire_post_execute(self, cell)
                                    # Same post-execute ACC event as the CLI
                                    # path (handle_scratchpad) — this inline
                                    # streaming exec bypasses that handler, so
                                    # without this scratchpad_killed/result
                                    # would never fire here and detect_kill_loop
                                    # would be blind in the streaming product.
                                    observe_scratchpad_cell(
                                        self, tc.input.get("name", ""), cell
                                    )
                                    yield StreamToolResult(
                                        name=tc.name,
                                        action="exec",
                                        content=json.dumps(asdict(cell)),
                                        id=tc.id,
                                    )
                                    # Under its own name: hosts read a message
                                    # named "scratchpad" as the cell's result.
                                    for user_text in user_texts:
                                        if user_text.text.strip():
                                            yield StreamToolResult(
                                                name=PRINT_TO_USER, action="message",
                                                content=user_text_message(user_text), id=tc.id,
                                            )
                                if self._episodic is not None and cell is not None:
                                    self._episodic.log_turn(
                                        self._turn_count + 1,
                                        "scratchpad",
                                        (cell.stdout or ""),
                                        description=description,
                                    )
                        elif (
                            tc.name == "connect_new_datasource"
                            or (
                                tc.name == "publish_or_preview"
                                and tc.input.get("action") == "publish"
                            )
                        ):
                            # Interactive tool — pause spinner AND escape
                            # watcher. `select_path` is deliberately NOT here:
                            # elicit() owns its own spinner and watcher
                            # handling, and EscapeWatcher._paused is a boolean
                            # flag rather than a counter, so a nested pause
                            # would let the first resume() hand the terminal
                            # back while this branch still believed it was
                            # paused.
                            yield StreamTaskProgress(
                                phase="interactive",
                                message="",
                            )
                            if self.escape_watcher:
                                self.escape_watcher.pause()
                            try:
                                agen = self._dispatch_draining(tc)
                                try:
                                    async for _kind, _payload in agen:
                                        if _kind == "event":
                                            yield _payload
                                        else:
                                            _outcome = _payload
                                finally:
                                    await agen.aclose()
                                # See the twin drain on the general branch
                                # below.
                                while not self.emitter.empty():
                                    yield self.emitter.get_nowait()
                                result_text = _outcome.content
                                tool_ok = _outcome.ok
                                tool_reason = _outcome.reason
                            finally:
                                if self.escape_watcher:
                                    self.escape_watcher.resume()
                            yield StreamTaskProgress(
                                phase="analyzing",
                                message="Analyzing results...",
                            )
                        else:
                            # Non-scratchpad, non-interactive tool — track elapsed.
                            # dispatch_tool_stream() forwards ToolProgress markers
                            # from a streaming handler as they arrive; a plain
                            # (non-streaming) handler yields exactly one item (its
                            # result), so this same loop works for both kinds.
                            yield StreamTaskProgress(
                                phase="tool_start",
                                message=tc.name,
                            )
                            # Runs through _dispatch_draining (ENG-1276/ask-user,
                            # #292) so a generic tool can elicit() mid-call just
                            # like the interactive branch above. ToolProgress
                            # markers (ENG-763) are relayed by dispatch_tool
                            # itself via session.emitter — _dispatch_draining
                            # forwards them here as ordinary ("event", ev)
                            # tuples, no different from an ask_user event.
                            # (answer_wait_s was reset with _tool_t0 above.)
                            _tool_error: Exception | None = None
                            agen = self._dispatch_draining(tc)
                            try:
                                try:
                                    async for _kind, _payload in agen:
                                        if _kind == "event":
                                            yield _payload
                                        else:
                                            _outcome = _payload
                                finally:
                                    await agen.aclose()
                                # Anything a tool queued after the helper handed us
                                # the result — a background task outliving its tool
                                # call — would otherwise sit in the queue until the
                                # next tool's drain, or forever if this was the last
                                # tool of the turn, leaving a published card that is
                                # never retired. Not reachable by any tool today
                                # (every ask_user emit happens inside elicit(),
                                # before the handler returns, and a
                                # generate_artifact sub-agent runs inside the drained
                                # window too), so this is a guard for the next one.
                                #
                                # An ordinary in-loop yield, deliberately NOT in a
                                # `finally`: you cannot yield from an async
                                # generator's finally.
                                while not self.emitter.empty():
                                    yield self.emitter.get_nowait()
                                _found = getattr(_outcome, "web_sources", None)
                                if isinstance(_found, StreamWebSources):
                                    # The pages a search tool found, under
                                    # this call's step (ENG-6076).
                                    yield replace(_found, tool_use_id=tc.id)
                                result_text = _outcome.content
                                tool_ok = _outcome.ok
                                tool_reason = _outcome.reason
                            except Exception as exc:
                                # Caught locally ONLY so the tool_done marker
                                # below can still be yielded from ordinary
                                # (non-unwinding) execution; re-raised right
                                # after, so the outer handler a few lines below
                                # still builds "Tool 'x' failed: ...".
                                # GeneratorExit is a BaseException, not an
                                # Exception, so cancellation via the consumer
                                # closing this generator is NOT caught here —
                                # it propagates straight through and the
                                # generator closes without a tool_done, same as
                                # any other stream abort. NOT a try/finally
                                # with a yield inside: yielding while the
                                # generator is being closed raises "async
                                # generator ignored GeneratorExit".
                                _tool_error = exc

                            # Human thinking time is not the tool's runtime:
                            # a 4-minute ask_user would otherwise show up in
                            # the CLI report and in telemetry as a slow tool.
                            _tool_elapsed = (
                                _time.monotonic() - _tool_t0 - self.answer_wait_s
                            )
                            # A raised exception is a definitive failure verdict
                            # regardless of tool_ok — without this, tool_done
                            # firing (guaranteed even on error, by design) with
                            # no verdict at all rendered as an unconditional
                            # success in every consumer (PR #304 review): the
                            # CLI printed a green checkmark for a tool that
                            # just raised.
                            yield StreamTaskProgress(
                                phase="tool_done",
                                message=tc.name,
                                eta_seconds=max(_tool_elapsed, 0.0),
                                id=tc.id,
                                ok=False if _tool_error is not None else tool_ok,
                            )
                            if _tool_error is not None:
                                raise _tool_error
                            if (
                                tc.name == "scratchpad"
                                and tc.input.get("action") == "dump"
                            ):
                                yield StreamToolResult(name=tc.name, action="dump", content=result_text, id=tc.id)
                                result_text = (
                                    "The full notebook has been displayed to the user above. "
                                    "Do not repeat it. Here is the content for your reference:\n\n"
                                    + result_text
                                )
                            elif (
                                tc.name == "generate_image"
                                and tool_ok is True
                                and isinstance(result_text, str)
                            ):
                                # The saved image's JSON (its project-relative
                                # `path`, size, model, usage), so a host shows
                                # the picture inline (ENG-4024). Only on
                                # success: a failure has no picture to show.
                                yield StreamToolResult(name=tc.name, content=result_text, id=tc.id)
                    except Exception as exc:
                        # A raise is a definitive failure verdict (ENG-1276).
                        result_text = f"Tool '{tc.name}' failed: {exc}"
                        tool_ok = False
                        tool_reason = type(exc).__name__
                        _tool_error_type = _safe_error_type(exc)

                    # Per-tool-call analytics (ENG-1486): the verdict computed
                    # for the UI stream, finally aggregable. This is the one
                    # point every EXECUTED call flows through — all three
                    # dispatch branches, both the raise and the
                    # ToolOutcome.ok=False failure shapes — and only executed
                    # calls: discarded/damaged calls `continue` before
                    # `_tool_t0`, and structured-output extractions
                    # (`generate_object_code`) never enter tool dispatch at
                    # all. Human wait is subtracted so an ask_user answered
                    # after four minutes is not booked as a slow tool.
                    # Prefer the duration the branch already stopped the clock
                    # on — the same value `tool_done` displays. Re-reading the
                    # clock here would bill the consumer's pull latency for
                    # the events yielded in between (`tool_done`, and a
                    # `StreamToolResult` for a scratchpad `dump`) to the tool.
                    # Small and always upward, but it lands on exactly the
                    # "how slowly" metric this event exists to answer, and it
                    # would make the booked duration disagree with the
                    # displayed one (#390 review). Branches that never stopped
                    # the clock fall back to reading it now.
                    #
                    # The fallback's `- answer_wait_s` is inert TODAY and kept
                    # for the day it isn't: `elicit()` is the only writer of
                    # that counter, and its only callers (`handle_select_path`,
                    # `handle_ask_user`) both route to the branch above, which
                    # never reaches this fallback. Verified dynamically too —
                    # asserting the counter is 0.0 here passes the whole suite,
                    # across the 29 tests that do reach this line.
                    #
                    # KNOWN LIMIT, not covered by that subtraction: the
                    # interactive branch's tools (`connect_new_datasource`,
                    # `publish_or_preview` publish) collect human input via
                    # `prompt_or_cancel`, which does NOT feed `answer_wait_s`.
                    # Their duration therefore includes however long the human
                    # spent typing — measured at 401ms for a 0.4s stand-in, so
                    # minutes of real credential entry. Read p95 for those two
                    # names as "wall-clock of an interactive flow", never as
                    # tool performance. Fixing it needs a session-scoped
                    # accumulator behind `prompt_or_cancel`, which is a change
                    # to the CLI prompt path rather than to this event.
                    self._emit_tool_completed(
                        name=tc.name,
                        ok=tool_ok,
                        duration_ms=max(
                            _tool_elapsed if _tool_elapsed is not None
                            else _time.monotonic() - _tool_t0 - self.answer_wait_s,
                            0.0,
                        ) * 1000.0,
                        error_type=_tool_error_type,
                        reason=tool_reason,
                    )
                    # Every executed call passes here once with its final
                    # verdict, so the hand-back report lists each step once.
                    self._turn_steps.append(_TurnStep(
                        description=_step_description(tc),
                        errored=tool_ok is False,
                        not_run=tool_reason in CELL_NOT_RUN_REASONS,
                    ))

                    if _is_held_write_result(tc.name, result_text):
                        attempt_had_held_write = True
                    if tc.name in ("generate_artifact", "edit_artifact"):
                        attempt_made_page = True
                        attempt_artifact_calls += 1
                        if _is_verified_artifact_result(tc.name, result_text, tool_ok):
                            attempt_verified_artifacts += 1
                        else:
                            attempt_had_error = True
                    elif tool_ok is False or bool(_tool_error_type):
                        attempt_had_error = True
                    elif tool_ok is None and isinstance(result_text, str) and (
                        f"Tool '{tc.name}' failed:" in result_text
                        or result_text.startswith("Error:")
                        or "ERROR:" in result_text[:200].upper()
                    ):
                        attempt_had_error = True

                    if isinstance(result_text, list):
                        # Multimodal tool result — scrub credentials from text
                        # blocks (image payloads carry no secrets). A list
                        # result signals success unless the handler explicitly
                        # said otherwise (ENG-1276), so mirror the matching
                        # branch of `_apply_error_tracking` instead of running
                        # the full string-only nudge logic.
                        scrubbed_blocks = [
                            {**b, "text": scrub_credentials(b.get("text", ""))}
                            if b.get("type") == "text"
                            else b
                            for b in result_text
                        ]
                        # NOTE for whoever migrates the first multimodal handler to declare
                        # ok=False: the streak climbs here, but the resilience-nudge and
                        # circuit-breaker TEXT are only appended by _apply_error_tracking
                        # on the string path — this branch skips it, so the model is never
                        # told to stop retrying. When that handler exists, append the nudge
                        # as an extra {"type": "text"} block here (#308 review).
                        if tool_ok is False:
                            error_streak[tc.name] = error_streak.get(tc.name, 0) + 1
                        else:
                            error_streak[tc.name] = 0
                            resilience_nudged.discard(tc.name)
                        if self._episodic is not None:
                            self._episodic.log_turn(
                                self._turn_count + 1,
                                "tool_result",
                                f"[{tc.name} → multimodal result]",
                                tool=tc.name,
                            )
                        self._acc_observe(
                            "tool_result",
                            {"name": tc.name, "success": tool_ok is not False, "error": ""},
                            severity=5 if tool_ok is False else 1,
                            round_idx=self._turn_tool_rounds,
                        )
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": tc.id,
                                "content": scrubbed_blocks,
                            }
                        )
                        continue

                    # Process output gets scrub_output where it is read, such as scratchpad cells
                    # and backend logs. Other tools return source the model may write back.
                    result_text = scrub_credentials(result_text)
                    if self._episodic is not None:
                        self._episodic.log_turn(
                            self._turn_count + 1,
                            "tool_result",
                            result_text,
                            tool=tc.name,
                        )
                    self._record_root_cause(tool_ok, tool_reason, result_text)
                    # A cell the user declined never ran, so asking again is not a loop.
                    repeats = (
                        0 if tool_reason in CELL_NOT_RUN_REASONS
                        else self._repeated_calls.record(tc.name, tc.input, result_text)
                    )
                    result_text = self._apply_error_tracking(
                        result_text, tc.name, error_streak, resilience_nudged,
                        ok=tool_ok, reason=tool_reason,
                    )
                    if repeats >= REPEATS_BEFORE_NOTICE:
                        withhold = repeats >= REPEATS_BEFORE_WITHHOLD
                        result_text += repeat_notice(tc.name, repeats, withhold)
                        if withhold:
                            repeated_tools.add(tc.name)
                            logger.info(
                                "identical-call loop: '%s' %d times, withholding it for the next round",
                                tc.name, repeats,
                            )
                    # ACC: tool_result emit. Prefer the handler's own verdict
                    # (ENG-1276); heuristic text-detection only for handlers
                    # that haven't declared one — the conventional
                    # "Tool 'X' failed" prefix plus "Error:"-prefixed returns.
                    if tool_ok is not None:
                        _failed = not tool_ok
                    else:
                        _failed = (
                            f"Tool '{tc.name}' failed:" in result_text
                            or result_text.startswith("Error:")
                            or "ERROR:" in result_text[:200].upper()
                        )
                    self._acc_observe(
                        "tool_result",
                        {
                            "name": tc.name,
                            "success": not _failed,
                            "error": result_text[:300] if _failed else "",
                        },
                        severity=5 if _failed else 1,
                        round_idx=self._turn_tool_rounds,
                    )
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tc.id,
                            "content": result_text,
                        }
                    )

                # ACC Layer 2 — mid-turn nudge. No-op when mode != "active"
                # or when no new patterns fired this round. When it does
                # fire, the lesson text appears inline alongside tool_results
                # so the LLM sees the alarm before its next decision.
                self._acc_maybe_nudge(tool_results)

                # Only on turns with MCP tools: without them the scratchpad is
                # the only way to the data, and the notice points at tools the
                # turn does not have.
                idle_scratchpad_rounds = (
                    idle_scratchpad_rounds + 1
                    if self._mcp_sessions and round_is_idle(llm_response.tool_calls)
                    else 0
                )
                withhold_scratchpad = idle_scratchpad_rounds >= IDLE_ROUNDS_BEFORE_WITHHOLD
                if withhold_scratchpad:
                    logger.info(
                        "idle scratchpad loop: %d rounds — withholding scratchpad for the next round",
                        idle_scratchpad_rounds,
                    )
                    tool_results.append({"type": "text", "text": IDLE_SCRATCHPAD_NOTICE})
                # Text the user added while this round ran (ENG-4194), in the
                # same message so turns still alternate. Not after a question
                # nobody answered: the turn ends below with no model call.
                # A separate text block, never inside a tool_result: only this
                # form is the user's (see the system prompt). Read once the
                # next model call completes (`_confirm_user_inputs_read`).
                _added = (
                    self._take_user_input_block()
                    if self._unanswered_question is None else None
                )
                if _added is not None:
                    tool_results.append(_added)

                self._append_history({"role": "user", "content": tool_results})
                # Every model call resends the whole history: one render
                # screenshot in it, the newest, is enough.
                drop_older_screenshots(self._history)

                # The turn ends here, on anton's own line, with no model call:
                # one would get to answer the question itself. The answer, when
                # it comes, starts the next turn.
                if self._unanswered_question is not None:
                    for event in self._unanswered_question_events(cancels_continuation=self._continuation_pending):
                        yield event
                    _reply_persisted = True
                    break

                # Rebuild: a tool this round (e.g. recall_skill) may have
                # registered new tools the follow-up must see.
                tools = self._build_tools()
                if withhold_scratchpad:
                    tools = without_scratchpad(tools)
                if repeated_tools:
                    tools = without_tools(tools, repeated_tools)

                # Signal that tools are done and LLM is now reasoning
                _reasoning_t0 = _time.monotonic()
                yield StreamTaskProgress(
                    phase="reasoning_start", message="Thinking..."
                )

                # Stream follow-up
                response = None
                async for event in self.plan_stream_with_recovery(
                    system=system, tools=tools
                ):
                    # Capture reasoning elapsed on first text, reasoning, or
                    # tool event — a StreamReasoningDelta means the model has
                    # already started reasoning, same signal as the first
                    # text token.
                    if _reasoning_t0 and isinstance(
                        event, (StreamTextDelta, StreamReasoningDelta, StreamComplete)
                    ):
                        _reasoning_elapsed = _time.monotonic() - _reasoning_t0
                        _reasoning_t0 = 0  # only fire once
                        yield StreamTaskProgress(
                            phase="reasoning_done",
                            message="",
                            eta_seconds=_reasoning_elapsed,
                        )
                    yield event
                    if isinstance(event, StreamComplete):
                        response = event

                if response is None:
                    return
                llm_response = response.response

                # Continuation rounds carry the longest history, so this is
                # where the output budget runs out first.
                if self._needs_truncation_recovery(llm_response):
                    response = None
                    async for event in self._recover_truncated_stream(
                        llm_response, system=system, tools=tools
                    ):
                        yield event
                        if isinstance(event, StreamComplete):
                            response = event

                    if response is None:
                        return
                    llm_response = response.response

                async for event in self._compact_proactively(llm_response.usage):
                    yield event

            # A cell that crosses the limit mid-round leaves the round's other
            # calls not run, and the model may answer that in text, which ends
            # the tool loop before its per-round check comes round again. The
            # limit cut that answer short, so it is asked about here too.
            if _time_limit_refused_calls and not _time_limit_hit and self._time_limit_reached():
                _time_limit_refused_calls = False
                agen = self._ask_to_continue_past_limit("time_limit", user_message)
                try:
                    async for _kind, _payload in agen:
                        if _kind == "event":
                            yield _payload
                finally:
                    await agen.aclose()
                reply = llm_response.content or ""
                self._append_history({"role": "assistant", "content": reply})
                _reply_persisted = True
                if self._time_limit_reached():
                    _time_limit_hit = True
                    if self._turn_cost is not None:
                        self._turn_cost.ended_by = "time_limit"
                    self._append_history(
                        {"role": "user", "content": self._time_limit_notice()}
                    )
                    yield StreamTaskProgress(
                        phase="analyzing",
                        message="Reached this task's time limit — checking in with you...",
                    )
                    async for event in self._stream_handback_diagnosis(
                        system=system, label="time-limit", answered=_reply_answers(response=llm_response),
                        cancels_continuation=self._continuation_pending, limit="time_limit",
                    ):
                        yield event
                    break
                # Keep going: the answer above stopped at the limit, so the
                # work resumes, the steps that were not run included.
                self._append_history(
                    {
                        "role": "user",
                        "content": (
                            f"{_CHECK_NOTE} The user chose to keep going past this task's "
                            "time limit. Continue the user's original request where you "
                            "left off, including the steps that were not run; do not redo "
                            "tool work already done. Your next reply replaces the previous "
                            "one in what the user sees, so it must stand on its own."
                        ),
                    }
                )
                self._time_limit_resumed = True
                yield StreamTaskProgress(
                    phase="continuation",
                    message="Continuing past the time limit...",
                )
                response = None
                # Rebuilt so a tool withheld for the last round is back.
                tools = self._build_tools()
                async for event in self.plan_stream_with_recovery(
                    system=system, tools=tools
                ):
                    yield event
                    if isinstance(event, StreamComplete):
                        response = event
                if response is None:
                    return
                llm_response = response.response
                continue

            # The model finished with added user text still unread (ENG-4194):
            # show it and take another round instead of ending on an answer
            # that ignores it. Capped so a stream of additions can't hold the
            # turn open; later ones stay unread for `take_unread_user_inputs`.
            if (
                not _max_rounds_hit
                and not _spend_ceiling_hit
                and not _time_limit_hit
                and not self._spend_ceiling_stops_the_tool_loop()
                and not self._time_limit_reached()
                and self._unanswered_question is None
                and self._user_input_rounds < _MAX_USER_INPUT_ROUNDS
            ):
                _added = self._take_user_input_block()
                if _added is not None:
                    self._user_input_rounds += 1
                    _extra = [_added, {"type": "text", "text": _USER_INPUT_REPLY_CLAUSE}]
                    _last = self._history[-1] if self._history else None
                    if (llm_response.content or "").strip():
                        self._append_history(
                            {"role": "assistant", "content": llm_response.content}
                        )
                        self._append_history({"role": "user", "content": _extra})
                    elif _last is not None and _last.get("role") == "user":
                        # A blank answer is not kept: an empty assistant message
                        # is no answer to replace, and some providers reject it.
                        # The added text joins the user message it follows, so
                        # the history still alternates.
                        if isinstance(_last.get("content"), str):
                            _last["content"] = [{"type": "text", "text": _last["content"]}]
                        _last["content"] = list(_last["content"]) + _extra
                    else:
                        self._append_history({"role": "user", "content": _extra})
                    # Same boundary as a verifier continuation: the next reply
                    # supersedes the one the user just read.
                    yield StreamTaskProgress(
                        phase="continuation",
                        message="Taking your added message into account...",
                    )
                    response = None
                    # Rebuilt so a tool withheld for the last round is back.
                    tools = self._build_tools()
                    async for event in self.plan_stream_with_recovery(
                        system=system, tools=tools
                    ):
                        yield event
                        if isinstance(event, StreamComplete):
                            response = event
                    if response is None:
                        return
                    llm_response = response.response
                    _carried_rounds = attempt_rounds
                    _carried_substantive_rounds = attempt_substantive_rounds
                    _carried_made_page = attempt_made_page
                    _carried_artifact_calls = attempt_artifact_calls
                    _carried_verified_artifacts = attempt_verified_artifacts
                    _carried_had_held_write = attempt_had_held_write
                    continue

            # --- Completion verification ---
            # Skip when too few tool rounds were used (pure Q&A and, at the
            # default of 2, single-round turns), when we hit the max-rounds
            # hard stop, or after an unanswered question.
            # An unattended task may ask for confirmation before using any
            # tools. Check that reply for questions and refusals without starting more work.
            short_reply = attempt_rounds < self._verify_min_tool_rounds
            if (
                (short_reply and (
                    not self._scheduled_run or self._verifier_latch.latched
                    or self._turn_continuations >= self._max_continuations
                ))
                or _max_rounds_hit
                or _spend_ceiling_hit
                or _time_limit_hit
                or self._unanswered_question is not None
            ):
                break

            # Append the assistant's final text so the verifier can see it.
            # Once this has run, the post-loop fallback must NOT append `reply`
            # again — doing so is what put the rejected reply in history twice
            # on every hand-back turn (ENG-1155).
            reply = llm_response.content or ""
            self._append_history({"role": "assistant", "content": reply})
            _reply_persisted = True

            if self._turn_continuations >= self._max_continuations:
                # Budget exhausted — ask LLM to diagnose and present to user
                self._append_history(
                    {
                        "role": "user",
                        "content": (
                            f"{_CHECK_NOTE} You have attempted to complete this task multiple times "
                            "but verification indicates it is still not done. Do NOT try again. "
                            "Instead:\n"
                            "1. Summarize exactly what was accomplished so far.\n"
                            "2. Identify the specific blocker or failure preventing completion.\n"
                            "3. Suggest concrete next steps the user can take to unblock this.\n"
                            f"4. {_SOLVABILITY_CLAUSE}\n"
                            "Be honest and specific — do not be vague about what went wrong. "
                            + _HANDBACK_NOT_USER_CLAUSE
                        ),
                    }
                )
                yield StreamTaskProgress(
                    phase="analyzing", message="Diagnosing incomplete task..."
                )
                if self._turn_cost is not None:
                    self._turn_cost.ended_by = "handback_budget"
                async for event in self._stream_handback_diagnosis(
                    system=system, label="budget-exhausted", answered=_reply_answers(response=llm_response),
                    cancels_continuation=self._continuation_pending,
                ):
                    yield event
                # Consolidation still runs after diagnosis
                break

            # A verifier that already produced no verdict twice will keep
            # failing for this model (ENG-1095's forced-tool_choice 400 is
            # per-model, not per-call). Skip the verdict rather than pay a
            # full-history diagnosis every turn and show "checking in" each time
            # (ENG-1155). The turn ends on the model's own answer, which is
            # already in history — unverified, but that beats a per-turn
            # interruption we know the cause of.
            # Re-probe occasionally so the latch can't outlive its cause: the
            # user may switch off the broken model while it is latched, or the
            # gateway fix may land. Without this, "reset on a successful verdict"
            # is unreachable — a latched verifier skips every verdict call, so there
            # is never another success to reset on. A re-probe that produces no
            # verdict stays latched and does NOT re-diagnose (the latched branch
            # below breaks before the diagnosis), so the cost is one FAILED
            # verdict attempt per window — which for a truncation is the whole
            # ladder, two calls, not one. See `_reprobe_turns_for` for why the
            # window depends on what failed last. A re-probe hitting a typed
            # TransientProviderError ends the turn on its answer, unverified, or
            # falls through to the honest diagnosis when there is none, and
            # leaves the latch set — those never latch by definition, so only a
            # successful verdict clears it.
            if self._verifier_latch.latched:
                self._verifier_latch.skips += 1
                reprobe_turns = _reprobe_turns_for(self._verifier_latch.last_no_verdict)
                if self._verifier_latch.skips < reprobe_turns:
                    logger.info(
                        "completion-verifier skipped — latched (%s) "
                        "(skip %d/%d before re-probe); "
                        "continuation=%d/%d tool_rounds=%d",
                        # States what happened, never why it was enough: a
                        # denial latches on call one and a failed re-probe can
                        # leave the count below the threshold, so any sentence
                        # naming the threshold here would sometimes be false.
                        "deterministic denial: billing or model access"
                        if self._verifier_latch.reason == "denied"
                        else f"{self._verifier_latch.reason}, "
                        f"{self._verifier_latch.no_verdict_failures} verdict "
                        "call(s) with no successful verdict since",
                        self._verifier_latch.skips,
                        reprobe_turns, self._turn_continuations,
                        self._max_continuations, self._turn_tool_rounds,
                    )
                    # Stamp the books: this turn books ended_by="completed"
                    # but was NOT verified — without the flag it is
                    # byte-identical in analytics to a verified pass and
                    # silently joins the honest-stop denominator (ENG-1632
                    # review). Stamped here, never read from latch state at
                    # emit (late finalizers would see a later turn's state).
                    if self._turn_cost is not None:
                        self._turn_cost.verification_skipped = True
                        # ...and WHY it was skipped (ENG-1858): no call was
                        # made this turn, so there is no exception type — the
                        # latch reason is the whole story. No fallback: the
                        # reason is always set before the latch, and guessing
                        # "hard" here would file a capability claim we never saw.
                        self._turn_cost.verifier_failure = (
                            f"latched_{self._verifier_latch.reason}"
                        )
                    break

            # A continuation round would only edit a page out of repair cells
            # again. Before the re-probe below, which this turn leaves due.
            if self._out_of_repairs:
                logger.info(
                    "completion-verifier skipped — out of repair cells: %s",
                    ", ".join(sorted(f"{key.slug}/{key.page}" for key in self._out_of_repairs)),
                )
                if self._turn_cost is not None:
                    self._turn_cost.verification_skipped = True
                    self._turn_cost.verifier_failure = "out_of_repairs"
                break

            if self._verifier_latch.latched:
                logger.info(
                    "completion-verifier re-probing after %d skipped verifications",
                    self._verifier_latch.skips,
                )
                self._verifier_latch.skips = 0

            # Deterministic fast-path for unambiguous completed turns (never runs
            # on latch re-probes, continuation attempts, or any turn with tool
            # errors or error/refusal/uncertainty wording in the reply).
            _clean_reply = _is_clean_reply_for_fast_complete(reply)
            if not self._verifier_latch.latched and self._turn_continuations == 0 and not attempt_had_error and _clean_reply:
                # A page passing its browser check says nothing about the rest of the request.
                single_action_round = (
                    self._verify_min_tool_rounds >= 2
                    and attempt_substantive_rounds < self._verify_min_tool_rounds
                    and not attempt_made_page
                )
                if single_action_round and self._scheduled_run:
                    # Even a clean unattended reply can ask for input or decline
                    # a request. Check for both without forcing continuation.
                    short_reply = True
                elif single_action_round:
                    logger.info(
                        "completion-verifier fast-path=COMPLETE reason=single_action_round "
                        "continuation=%d/%d tool_rounds=%d",
                        self._turn_continuations,
                        self._max_continuations,
                        self._turn_tool_rounds,
                    )
                    if self._turn_cost is not None:
                        # Not verified: without the flag this turn books like a verified pass.
                        self._turn_cost.verification_skipped = True
                        self._turn_cost.verifier_failure = "fast_path_single_action_round"
                    break

            # Ask the cheap coding model to self-assess completion over a compact,
            # text-rendered view of the recent conversation (ENG-716). The
            # assistant's latest reply is already in history (appended above).
            # With what the user added mid-turn, so a retraction counts (ENG-4194).
            _verify_request = self._verify_request_text(user_message)
            verifier_system, verify_messages = _build_verify_request(
                self._history, _verify_request
            )
            # Still latched here means this is the LLM re-probe: only an LLM verdict can clear it.
            jev_result = None if self._verifier_latch.latched else await self._jev_verdict(_verify_request)
            jev_decided = self._jev_decides(jev_result)
            _jev_active_undecided = (
                jev_result is not None
                and not jev_result.error
                and not jev_decided
            )
            _jev_flagged_issue = (
                jev_result is not None
                and not jev_result.error
                and jev_result.status not in (None, "COMPLETE")
            )
            _all_artifacts_verified = attempt_verified_artifacts == attempt_artifact_calls
            # Fast path 1: browser-verified artifact turn with 0 errors and 0 held writes.
            if (
                not jev_decided
                and not _jev_flagged_issue
                and not self._verifier_latch.latched
                and self._turn_continuations == 0
                and not self._scheduled_run
                and not attempt_had_error
                and not attempt_had_held_write
                and _clean_reply
                and attempt_artifact_calls > 0
                and _all_artifacts_verified
            ):
                if jev_result is not None:
                    self._record_jev(jev_result, False, None)
                logger.info(
                    "completion-verifier fast-path=COMPLETE reason=verified_artifact "
                    "continuation=%d/%d tool_rounds=%d",
                    self._turn_continuations,
                    self._max_continuations,
                    self._turn_tool_rounds,
                )
                if self._turn_cost is not None:
                    self._turn_cost.verification_skipped = True
                    self._turn_cost.verifier_failure = "fast_path_verified_artifact"
                break

            # Fast path 2: deterministic clean-turn fast path (when Jev is off/unavailable/errored)
            # — skips LLM verification when 0 tool errors, 0 unverified artifacts, 0 held writes /
            # pending approval gates, and a substantive (>=25 chars) reply with no unfinished
            # forward-promise or execution-failure/incomplete cues.
            if (
                not jev_decided
                and not _jev_active_undecided
                and not self._verifier_latch.latched
                and self._turn_continuations == 0
                and not self._scheduled_run
                # A threshold of 1 asks for a check on every tool-using turn.
                and self._verify_min_tool_rounds >= 2
                and not short_reply
                and not attempt_had_error
                and not attempt_had_held_write
                and _all_artifacts_verified
                and _is_substantive_clean_turn_reply(reply)
            ):
                if jev_result is not None:
                    self._record_jev(jev_result, False, None)
                logger.info(
                    "completion-verifier fast-path=COMPLETE reason=clean_turn "
                    "continuation=%d/%d tool_rounds=%d",
                    self._turn_continuations,
                    self._max_continuations,
                    self._turn_tool_rounds,
                )
                if self._turn_cost is not None:
                    self._turn_cost.verification_skipped = True
                    self._turn_cost.verifier_failure = "fast_path_clean_turn"
                break

            verdict = (
                _VerifierVerdict(status=jev_result.status, reason=f"Decided by Jev (p={jev_result.p_status:.2f}).")
                if jev_decided
                else None
            )
            # Which class of no-verdict failure this was. Everything except a
            # typed transient counts toward the latch; the class is kept so the
            # books can name it (ENG-1155/ENG-1858).
            verdict_failure: str | None = None
            # The last attempt's exception, kept only long enough to stamp
            # its TYPE on the turn books below (ENG-1858). `except ... as exc`
            # unbinds `exc` at the end of each clause, hence the copy.
            verdict_exc: BaseException | None = None
            # Reserve role="router" (effort=none) for short/ambiguous clean turns
            # and role="coding" strictly for turns with tool errors, unverified
            # artifacts, held writes, continuations, scheduled runs, or latched re-probes.
            _use_router_verifier = (
                not self._verifier_latch.latched
                and self._turn_continuations == 0
                and not attempt_had_error
                and not attempt_had_held_write
                and _all_artifacts_verified
                and not self._scheduled_run
                and callable(getattr(type(self._llm), "generate_object_router", None))
                and "generate_object_code" not in getattr(self._llm, "__dict__", {})
            )
            _verify_call = (
                self._llm.generate_object_router
                if _use_router_verifier
                else self._llm.generate_object_code
            )
            # Skipped when Jev decided; otherwise run the selected verifier role.
            verdict_budgets = () if jev_decided else _verifier_token_budgets(self._llm)
            for attempt, budget in enumerate(verdict_budgets):
                try:
                    with call_subpipeline("completion_verifier"):
                        verdict = await _verify_call(
                            _VerifierVerdict,
                            system=verifier_system,
                            messages=verify_messages,
                            max_tokens=budget,
                        )
                    break
                except StructuredOutputError as exc:
                    # A truncated verdict is a budget problem, not a verdict: the
                    # model narrated past `budget` before it reached the tool call
                    # (ENG-1081). Retry with more room. Any other structured-output
                    # failure won't be fixed by a bigger budget, so don't pay for it.
                    retrying = exc.truncated and attempt + 1 < len(verdict_budgets)
                    verdict_failure = "truncated" if exc.truncated else "hard"
                    verdict_exc = exc
                    # WARNING only when this attempt ends the loop: a truncation
                    # the larger budget recovers from is not a failure to report.
                    logger.log(
                        logging.INFO if retrying else logging.WARNING,
                        "completion-verifier verdict=%s budget=%d output_tokens=%d "
                        "stop_reason=%s error=%s retrying=%s",
                        truncation_verdict(exc),
                        budget, exc.output_tokens, exc.stop_reason,
                        _safe_error_detail(exc), retrying,
                    )
                    if not retrying:
                        break
                except ModelCallTimeoutError as exc:
                    # The verdict call sent nothing for its whole deadline, or
                    # an earlier call in the turn did and the latch failed this
                    # one before it was sent; exc.role names which. The answer
                    # already streamed, so the turn ends quietly on it,
                    # unverified, below. A retry would wait out another
                    # deadline, and a hand-back would need the same provider.
                    verdict_failure = "timeout"
                    verdict_exc = exc
                    logger.warning(
                        "completion-verifier verdict=TIMEOUT budget=%d role=%s model=%s",
                        budget, exc.role, exc.model,
                    )
                    break
                except ProviderAuthError:
                    # The client already made the one bounded confirmation
                    # attempt. ProviderAuthError subclasses ConnectionError,
                    # so it must stay ahead of the broad transient-verdict
                    # catch below or a confirmed verifier 401 is swallowed.
                    #
                    # This is deliberately unlike the wallet 402 and model 403
                    # on this same call, which break and latch quietly per the
                    # aux-surface reasoning at _DENIED_VERDICT_ERRORS: those
                    # say the request was refused, while a confirmed 401 says
                    # the credential is dead for every later call too. ENG-2116
                    # requires a confirmed refusal on a required planning,
                    # coding, or verifier call to reach the host as
                    # provider_auth so the reconnect action survives. The cost
                    # is that a turn whose reply already streamed still ends in
                    # an auth error.
                    raise
                except _DENIED_VERDICT_ERRORS as exc:
                    # Deterministic denial — see _DENIED_VERDICT_ERRORS (and the
                    # ordering note there: this clause must stay ahead of the
                    # transient tuple). Retrying, diagnosing, or telling the
                    # user buys nothing: handled below by latching silently.
                    verdict_failure = "denied"
                    verdict_exc = exc
                    logger.warning(
                        "completion-verifier verdict=DENIED budget=%d model=%s error=%s",
                        budget, self._llm.coding_model, _safe_error_detail(exc),
                    )
                    break
                except _TRANSIENT_VERDICT_ERRORS as exc:
                    # Explicitly NOT a latch candidate. The latch is for a model
                    # that cannot produce a verdict at all (kimi-K3 rejecting the
                    # forced tool_choice with a 400, ENG-1095) — a statement about
                    # capability. A transient failure is the opposite claim:
                    # retryable, and typed ones are already retried upstream
                    # (ENG-673). Counting them would let two provider blips
                    # disable verification for a whole re-probe window. After an
                    # answer, the turn ends on it, unverified; with no answer, it
                    # gets the honest diagnosis. Either way it doesn't latch. See
                    # `_TRANSIENT_VERDICT_ERRORS` for what qualifies.
                    verdict_failure = "transient"
                    verdict_exc = exc
                    logger.warning(
                        "completion-verifier verdict=TRANSIENT budget=%d error=%s",
                        budget, _safe_error_detail(exc),
                    )
                    break
                except Exception as exc:
                    # Enough to tell the failure modes apart — four used to
                    # collapse into one "verifier unavailable" line — but never
                    # the exception message, which can carry conversation
                    # content (ENG-1081).
                    verdict_failure = "hard"
                    verdict_exc = exc
                    logger.warning(
                        "completion-verifier verdict=ERROR budget=%d error=%s",
                        budget, _safe_error_detail(exc),
                    )
                    break

            if jev_result is not None:
                llm_status = verdict.status if verdict is not None and not jev_decided else None
                self._record_jev(jev_result, jev_decided, llm_status)

            if verdict is None and self._turn_cost is not None:
                # Every no-verdict exit below — short reply, denied latch, hard
                # latch, failed re-probe, honest handback — books the SAME two
                # facts, so stamp them once here rather than at each site
                # (ENG-1858). Class + exception type only; the exception
                # message can quote conversation content and never leaves
                # the process.
                self._turn_cost.verifier_failure = verdict_failure or "hard"
                self._turn_cost.verifier_error_type = _verifier_error_type(
                    verdict_exc
                )

            if short_reply and (verdict is None or verdict.status not in ("WAITING", "PARTIAL_REFUSAL", "FULL_REFUSAL")):
                # Unverified turn — see the latched-skip stamp above.
                if verdict is None and self._turn_cost is not None:
                    self._turn_cost.verification_skipped = True
                break

            if verdict is not None:
                # A working LLM verdict clears the latch: whatever was failing
                # (transient provider error, a model the user has since changed)
                # is no longer failing. A Jev verdict says nothing about the LLM.
                if not jev_decided:
                    self._verifier_latch.no_verdict_failures = 0
                    self._verifier_latch.latched = False
                    self._verifier_latch.reason = ""
                    self._verifier_latch.last_no_verdict = ""
                status = verdict.status
                reason = verdict.reason.strip()
            else:
                if verdict_failure == "timeout":
                    # A silent provider says nothing about whether this model
                    # can produce a verdict, so the verifier latch is left
                    # alone. Unverified turn, as for the latched skip above.
                    # The deadline did latch the turn's model calls, so this
                    # must end the turn: any model call after it fails at once.
                    if self._turn_cost is not None:
                        self._turn_cost.verification_skipped = True
                    break
                if verdict_failure == "denied":
                    # A denied verdict recurs every turn by construction, so
                    # don't wait for a second sample: latch NOW and end the
                    # turn quietly on the reply that already streamed. No
                    # history injection, no diagnosis stream — the work
                    # succeeded and the user must not be told an "internal
                    # error" occurred (ENG-1632). Deliberately silent rather
                    # than auto-upgrading to the planning model: a missing
                    # check beats a surprise bill. The periodic re-probe still
                    # runs; a re-probe denied again lands back here and stays
                    # latched, so lifting the stop (adding credits, or raising
                    # a spent budget) self-heals within
                    # _VERIFIER_LATCH_REPROBE_TURNS turns.
                    #
                    # Scope note: the latch lives as long as its owner. A
                    # session-owned latch in a host that rebuilds the session
                    # per message spans one message, so lifting the stop recovers
                    # on the next one. A latch the host shares spans messages, so
                    # it recovers at the re-probe. Either way this branch
                    # is the guarantee the user is never told the turn failed.
                    self._verifier_latch.latched = True
                    # Through the same accumulator as every other class, but
                    # WITHOUT touching the counter: this branch latches on call
                    # one, so the threshold never applies to it.
                    self._note_latch_class("denied")
                    # INFO, unlike the other latch lines: this one latches on
                    # call one, so at WARNING it doubles verdict=DENIED above.
                    logger.info(
                        "completion-verifier latched after a deterministic "
                        "denial (billing or model access) — skipping "
                        "verification until the next re-probe; turn ends on the "
                        "already-streamed reply"
                    )
                    # Unverified turn — see the latched-skip stamp above.
                    if self._turn_cost is not None:
                        self._turn_cost.verification_skipped = True
                    break
                if verdict_failure == "transient" and _reply_answers(response=llm_response):
                    # The provider failed the verdict call, often a rate limit, after
                    # the answer streamed. The turn ends quietly on that answer,
                    # unverified, as for a deadline above. A diagnosis would be one
                    # more call to the provider that just failed, and its content
                    # filter or its error would then decide how an answered turn
                    # ends. The latch is left alone: a provider error says nothing
                    # about whether this model can produce a verdict.
                    logger.warning(
                        "completion-verifier got no verdict after a provider error; "
                        "the turn ends on the streamed answer, unverified"
                    )
                    if self._turn_cost is not None:
                        self._turn_cost.verification_skipped = True
                    break
                if verdict_failure in _LATCHING_VERDICT_FAILURES:
                    self._verifier_latch.no_verdict_failures += 1
                    # Before the latched check, so a failed re-probe joins the
                    # evidence rather than leaving the books naming only
                    # whichever class happened to latch first.
                    self._note_latch_class(verdict_failure)
                    if self._verifier_latch.latched:
                        # A failed re-probe: the cause is still there. Stay
                        # latched with its own log line — re-announcing "latched
                        # after N failures" with an ever-growing N would read as
                        # a new event each cycle. No re-diagnosis (one per
                        # latch).
                        logger.warning(
                            "completion-verifier re-probe failed — staying latched"
                        )
                        # Unverified turn — see the latched-skip stamp above.
                        if self._turn_cost is not None:
                            self._turn_cost.verification_skipped = True
                        break
                    if self._verifier_latch.no_verdict_failures >= _VERIFIER_LATCH_THRESHOLD:
                        # Threshold reached: the cause is established, so latch
                        # and skip the diagnosis on this turn too — a second
                        # "checking in" message plus a second full-history call
                        # buys nothing once the cause is known to recur. One
                        # diagnosis per latch.
                        #
                        # Counted: a provider that rejects the call itself
                        # (ENG-1095's 400 on forced `tool_choice`) and a ladder
                        # exhausted by a narrating model. Not counted: anything
                        # in `_TRANSIENT_VERDICT_ERRORS`; a deterministic denial
                        # latched on its own branch above. Also counted: any
                        # untyped error, some of which depend on the conversation
                        # (a content filter 400). On a host-shared latch, two of
                        # those skip verification for every conversation on the
                        # endpoint and model until the re-probe.
                        #
                        # Not strictly "consecutive": the counter is reset only
                        # by a *successful* verdict, since only a real verdict
                        # proves the model can produce one.
                        #
                        # The reason carries the class, so the books can tell
                        # latched_hard from latched_truncated rather than
                        # mislabelling one as the other.
                        self._verifier_latch.latched = True
                        logger.warning(
                            "completion-verifier latched after %d verdict calls that "
                            "produced no verdict (%s) with no successful verdict "
                            "between them — skipping verification until the next "
                            "re-probe, in %d turns",
                            self._verifier_latch.no_verdict_failures,
                            self._verifier_latch.reason,
                            _reprobe_turns_for(self._verifier_latch.last_no_verdict),
                        )
                        # Unverified turn — see the latched-skip stamp above.
                        if self._turn_cost is not None:
                            self._turn_cost.verification_skipped = True
                        break
                # The verifier call failed on every budget it was given —
                # truncated past the last retry, an unusable tool call, or a
                # provider error (the per-attempt logs above carry the detail).
                # That is not a verdict, so don't synthesize a fake COMPLETE
                # and stop in silence (ENG-1079: that made the agent look like
                # it had simply died on the first hurdle, with no way for the
                # user to help). Fail toward the same honest, model-generated
                # diagnosis used for STUCK below, so the task pauses with a
                # real message instead of nothing.
                logger.warning(
                    "completion-verifier verdict=ERROR continuation=%d/%d tool_rounds=%d "
                    "model=%s — failing toward an honest diagnosis, not a silent COMPLETE",
                    self._turn_continuations, self._max_continuations, self._turn_tool_rounds,
                    self._llm.coding_model,
                )
                self._append_history(
                    {
                        "role": "user",
                        "content": (
                            f"{_CHECK_NOTE} Your reply above stands, and nothing in it "
                            "was rejected. The automatic check on whether the task is "
                            "complete returned no verdict, so completeness is unconfirmed "
                            "rather than denied.\n\n"
                            "Tell the user what you did: what succeeded and anything that "
                            "did not, including any tool that returned an error. Do not "
                            "describe a failed step as done. Name a file only by a path "
                            "that appears verbatim in a tool result above. Never state a "
                            "path you intended to write or believe you wrote; where no tool "
                            "result gives one, say what you produced without naming a "
                            "location. Say whether anything still needs doing and ask how "
                            "they'd like to proceed. "
                            f"{_SOLVABILITY_CLAUSE} Write it for the user, without "
                            "referring to this check."
                        ),
                    }
                )
                yield StreamTaskProgress(
                    phase="analyzing",
                    message="Confirming what was completed...",
                )
                if self._turn_cost is not None:
                    self._turn_cost.ended_by = "handback_verifier_failure"
                async for event in self._stream_handback_diagnosis(
                    system=system, label="verifier-failure", answered=_reply_answers(response=llm_response),
                    cancels_continuation=self._continuation_pending,
                ):
                    yield event
                break

            logger.info(
                # No `reason` — it's the model's free-text justification, derived
                # from the user's conversation, and this is an ordinary app log.
                # It stays in the Langfuse trace, where that content belongs.
                "completion-verifier verdict=%s continuation=%d/%d tool_rounds=%d",
                status, self._turn_continuations, self._max_continuations, self._turn_tool_rounds,
            )

            if status in ("COMPLETE", "WAITING", "PARTIAL_REFUSAL", "FULL_REFUSAL"):
                # These are valid stops. Only an unanswered request for
                # input can be resolved by replying to a scheduled run.
                if self._scheduled_run and self._turn_cost is not None:
                    if status == "WAITING":
                        self._turn_cost.ended_by = "question_unanswered"
                    elif status == "FULL_REFUSAL":
                        self._turn_cost.ended_by = "task_refused"
                    elif status == "PARTIAL_REFUSAL":
                        self._turn_cost.ended_by = "partial_refusal"
                break
            if status == "STUCK":
                # Stuck — inject diagnosis request and let the LLM explain.
                self._append_history(
                    {
                        "role": "user",
                        "content": (
                            f"{_CHECK_NOTE} The check judged this task stuck: {reason}\n\n"
                            "Explain to the user what went wrong, what you tried, and "
                            "suggest specific next steps they can take to unblock this. "
                            f"{_SOLVABILITY_CLAUSE} Write it for the user, without "
                            "referring to this check."
                        ),
                    }
                )
                yield StreamTaskProgress(
                    phase="analyzing", message="Diagnosing blocked task..."
                )
                if self._turn_cost is not None:
                    self._turn_cost.ended_by = "handback_stuck"
                async for event in self._stream_handback_diagnosis(
                    system=system, label="stuck", answered=_reply_answers(response=llm_response),
                    cancels_continuation=self._continuation_pending,
                ):
                    yield event
                break

            # INCOMPLETE — continue working, unless the budget for this turn is
            # already gone.
            #
            # NOT because the per-round check misses continuation spend: an
            # earlier version of this comment said the round counter resets so
            # each pass "looks cheap", which is wrong — `TurnCost` is built once
            # per turn and `add()` accumulates, so the per-round check always
            # sees the turn's full running total. Deleting this gate on the
            # strength of disproving that rationale would still be a regression.
            #
            # The real reason: a continuation whose planning call returns a TEXT
            # reply never enters the tool loop, so the per-round check is never
            # reached and the turn would end `completed` with no hand-back at
            # all, however much it had spent (ENG-1286).
            if self._spend_ceiling_reached():
                # One-time exception (ENG-1893): the verifier we just ran
                # already judged this INCOMPLETE, and it also said the
                # remaining work is small — take that at its word once per
                # turn and keep going instead of asking. A verdict that
                # isn't confident (the default) falls straight through to
                # the ask below, unchanged from before this existed.
                if verdict.close_to_done and not self._spend_ceiling_grace_used:
                    self._grant_spend_ceiling_grace()
                if self._spend_ceiling_reached():
                    agen = self._ask_to_continue_past_limit("spend_ceiling", user_message)
                    try:
                        async for _kind, _payload in agen:
                            if _kind == "event":
                                yield _payload
                    finally:
                        await agen.aclose()
                if self._spend_ceiling_reached():
                    _spend_ceiling_hit = True
                    if self._turn_cost is not None:
                        self._turn_cost.ended_by = "spend_ceiling"
                    logger.info(
                        "spend ceiling reached at the continuation gate: tokens=%d "
                        "ceiling=%d continuation=%d — pausing to ask the user",
                        self._turn_cost.total_tokens if self._turn_cost else 0,
                        self._max_turn_tokens, self._turn_continuations,
                    )
                    self._append_history(
                        {"role": "user", "content": self._spend_ceiling_notice()}
                    )
                    # `_reply_persisted` is already True here — the verification block
                    # appends the assistant reply before requesting a verdict — so the
                    # post-loop fallback is already suppressed and only the diagnosis
                    # needs capturing.
                    yield StreamTaskProgress(
                        phase="analyzing",
                        message="Reached this task's token budget — checking in with you...",
                    )
                    async for event in self._stream_handback_diagnosis(
                        system=system, label="spend-ceiling", answered=_reply_answers(response=llm_response),
                        cancels_continuation=self._continuation_pending, limit="spend_ceiling",
                    ):
                        yield event
                    break

            # The time limit at the same gate, for the same reason: a
            # continuation that answers in text never reaches the per-round check.
            if self._time_limit_reached():
                agen = self._ask_to_continue_past_limit("time_limit", user_message)
                try:
                    async for _kind, _payload in agen:
                        if _kind == "event":
                            yield _payload
                finally:
                    await agen.aclose()
                if self._time_limit_reached():
                    _time_limit_hit = True
                    if self._turn_cost is not None:
                        self._turn_cost.ended_by = "time_limit"
                    self._append_history(
                        {"role": "user", "content": self._time_limit_notice()}
                    )
                    yield StreamTaskProgress(
                        phase="analyzing",
                        message="Reached this task's time limit — checking in with you...",
                    )
                    async for event in self._stream_handback_diagnosis(
                        system=system, label="time-limit", answered=_reply_answers(response=llm_response),
                        cancels_continuation=self._continuation_pending, limit="time_limit",
                    ):
                        yield event
                    break

            self._turn_continuations += 1
            if self._turn_cost is not None:
                self._turn_cost.continuations = self._turn_continuations
            self._append_history(
                {
                    "role": "user",
                    "content": (
                        f"{_CHECK_NOTE} The check judged the answer above unfinished "
                        f"(attempt {self._turn_continuations}/{self._max_continuations}): {reason}\n\n"
                        "Continue the user's original request where you left off; do not "
                        "redo tool work already done. If the data truly does not hold what "
                        "was asked, saying so plainly is a complete answer. Your next reply "
                        "replaces the previous one in what the user sees, so it must stand on "
                        "its own: restate everything they need, including anything you "
                        "already told them. Write it for the user, without referring to "
                        "this check."
                    ),
                }
            )
            # Its own phase, not `analyzing`: this is the boundary between an
            # answer the user already read and the one that supersedes it, and a
            # client accumulating deltas into one bubble cannot find it
            # otherwise. `analyzing` is emitted from several unrelated sites.
            yield StreamTaskProgress(
                phase="continuation",
                message=f"Task incomplete — continuing ({self._turn_continuations}/{self._max_continuations})...",
            )

            # Re-enter tool loop: get next LLM response with tools available.
            # Rebuilt so a scratchpad withheld for the last round is back.
            tools = self._build_tools()
            response = None
            async for event in self.plan_stream_with_recovery(
                system=system, tools=tools
            ):
                yield event
                if isinstance(event, StreamComplete):
                    response = event
            if response is None:
                return
            llm_response = response.response
            # Loop back to the top of the completion verification loop

        # Text-only final response — append to history, unless the verification
        # block already did. The old role-based guard was not enough: on a
        # hand-back turn the last entry is the SYSTEM injection, so this fired
        # and appended the rejected reply a second time (ENG-1155).
        if not _reply_persisted and (
            not self._history or self._history[-1].get("role") != "assistant"
        ):
            reply = llm_response.content or ""
            self._append_history({"role": "assistant", "content": reply})

        # Consolidation: replay scratchpad sessions to extract lessons
        if self._background_memory_active:
            self._maybe_consolidate_scratchpads()

    @staticmethod
    def _cell_fingerprint(cell) -> str:
        raw = "\x1f".join(
            str(getattr(cell, attr, "") or "")[:400]
            for attr in ("description", "code", "stdout", "stderr", "error")
        )
        return hashlib.sha1(raw.encode("utf-8", "replace")).hexdigest()[:12]

    def _load_consolidated_hashes(self) -> dict[str, list[str]]:
        cache = getattr(self, "_consolidated_cell_hashes", None)
        if isinstance(cache, dict):
            return cache
        hashes: dict[str, list[str]] = {}
        read_fn = getattr(self._scratchpads, "read_conversation_text", None)
        if callable(read_fn):
            try:
                raw = read_fn("_consolidated_cell_hashes.json")
                if isinstance(raw, str) and raw.strip():
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        for k, v in parsed.items():
                            if isinstance(k, str) and isinstance(v, list):
                                hashes[k] = [str(x) for x in v[-200:]]
            except Exception:
                pass
        self._consolidated_cell_hashes = hashes
        return hashes

    def _save_consolidated_hashes(self, hashes: dict[str, list[str]]) -> None:
        self._consolidated_cell_hashes = hashes
        write_fn = getattr(self._scratchpads, "write_conversation_text", None)
        if callable(write_fn):
            try:
                write_fn("_consolidated_cell_hashes.json", json.dumps(hashes))
            except Exception:
                pass

    def _load_consolidated_watermarks(self) -> dict[str, int]:
        """Return `{pad_name: cell_count}` already consolidated by this session."""
        cache = getattr(self, "_consolidated_cell_counts", None)
        if not isinstance(cache, dict):
            cache = {}
            self._consolidated_cell_counts = cache
        return cache

    def _save_consolidated_watermarks(self, watermarks: dict[str, int]) -> None:
        self._consolidated_cell_counts = watermarks

    def _maybe_consolidate_scratchpads(self) -> None:
        """Check if any scratchpad sessions have NEW unconsolidated cells worth replaying."""
        from anton.core.memory.consolidator import Consolidator

        consolidator = Consolidator()
        watermarks = self._load_consolidated_watermarks()
        persisted = self._load_consolidated_hashes()
        updated = False
        hashes_updated = False
        for pad_name, pad in self._scratchpads.pads.items():
            cells = list(pad.cells)
            watermark = watermarks.get(pad_name, 0)
            if watermark > len(cells):
                watermark = 0
                watermarks[pad_name] = 0
                updated = True
            seen_hashes = set(persisted.get(pad_name, []))
            candidate_cells = cells[watermark:]
            new_cells = [c for c in candidate_cells if self._cell_fingerprint(c) not in seen_hashes]
            if not new_cells:
                if watermark < len(cells):
                    watermarks[pad_name] = len(cells)
                    updated = True
                continue
            if consolidator.should_replay(new_cells):
                new_fps = [self._cell_fingerprint(c) for c in new_cells]
                watermarks[pad_name] = len(cells)
                persisted[pad_name] = (persisted.get(pad_name, []) + new_fps)[-200:]
                updated = True
                hashes_updated = True
                # Consolidator already replays these exact cells (including errors
                # and code), so drop duplicates from the cerebellum's per-turn
                # buffer to avoid firing two overlapping router calls on the same
                # errored cells. Single-cell errors still flow through cerebellum.
                cb = getattr(self, "_cerebellum", None)
                if isinstance(cb, Cerebellum) and cb.buffered_count:
                    fps_set = set(new_fps)
                    cb._buffered = [
                        c for c in cb._buffered
                        if self._cell_fingerprint(c) not in fps_set
                    ]
                asyncio.create_task(
                    self._consolidate(
                        new_cells,
                        pad_name=pad_name,
                        advanced_to=len(cells),
                        previous=watermark,
                        cell_hashes=new_fps,
                    )
                )
        if updated:
            self._save_consolidated_watermarks(watermarks)
        if hashes_updated:
            self._save_consolidated_hashes(persisted)

    def _rewind_consolidated_watermark(
        self,
        pad_name: str,
        advanced_to: int,
        previous: int,
        cell_hashes: list[str] | None = None,
    ) -> None:
        """Make a pad's cells eligible for consolidation again after a failed attempt."""
        watermarks = self._load_consolidated_watermarks()
        if watermarks.get(pad_name) == advanced_to:
            watermarks[pad_name] = previous
            self._save_consolidated_watermarks(watermarks)
        if cell_hashes:
            persisted = self._load_consolidated_hashes()
            existing = persisted.get(pad_name)
            if existing:
                drop = set(cell_hashes)
                persisted[pad_name] = [h for h in existing if h not in drop]
                self._save_consolidated_hashes(persisted)

    async def _consolidate(
        self,
        cells: list,
        *,
        pad_name: str | None = None,
        advanced_to: int = 0,
        previous: int = 0,
        cell_hashes: list[str] | None = None,
    ) -> None:
        """Run offline consolidation on a completed scratchpad session.

        `pad_name`, `advanced_to` and `previous` describe the watermark move
        made when this was scheduled; a failed or cancelled attempt puts it
        back so the cells are retried on a later turn.
        """
        from anton.core.memory.consolidator import Consolidator

        consolidator = Consolidator()
        try:
            engrams = await consolidator.replay_and_extract(cells, self._llm)
        except BaseException:
            if pad_name is not None:
                self._rewind_consolidated_watermark(pad_name, advanced_to, previous, cell_hashes=cell_hashes)
            raise
        if consolidator.last_replay_failed and pad_name is not None:
            self._rewind_consolidated_watermark(pad_name, advanced_to, previous, cell_hashes=cell_hashes)
            return
        if not engrams or self._cortex is None:
            return

        auto_encode = [e for e in engrams if not self._cortex.encoding_gate(e)]
        needs_confirm = [e for e in engrams if self._cortex.encoding_gate(e)]

        if auto_encode:
            await self._cortex.encode(auto_encode)

        if needs_confirm:
            self._queue_memory_confirmations(needs_confirm)

    def _queue_memory_confirmations(self, engrams: list[Engram]) -> None:
        """Hold engrams the encoding gate kept back until the person confirms them.

        The CLI shows them before its next prompt and encodes the ones the
        person keeps. A host that never reads the queue writes none of them.
        """
        self._pending_memory_confirmations.extend(engrams)
