"""Wire contract between the scratchpad-controller and the pod entrypoint.

Matches what the controller sends (`scratchpad_controller.anton_turn.request_line`)
and what cowork-server consumes off the reply stream. Intentionally minimal and
data-only: the entrypoint reads the request as the first newline-terminated JSON
line on stdin. An interactive turn keeps stdin open and reads one answer line
per user answer after it (see below); the controller never closes stdin on the
live-pod path, and its dev subprocess runner closes it only for
non-interactive turns.

Events written back on stdout (JSONL):
  {"kind": "delta", "text": "..."}   - streamed assistant text, one per chunk
  {"kind": "progress", "phase": "...", "message": "..."}  - phase notice, rate
      limited to one per 250ms except for the phases the entrypoint exempts.
      `phase: "continuation"` is the boundary the completion verifier crosses
      when it forces a continuation: the text after it supersedes the text
      before it, so cowork replaces the answer rather than appending to it.
      Exempt from the rate limit — dropping it reinstates the duplicated
      answer, since the replacement text still arrives either way.
      `phase: "handback"` is its counterpart: the turn is explaining instead
      of delivering that replacement, so the text after it adds to the answer
      rather than replacing it. Also exempt, and for a sharper reason —
      dropping it lets the explanation pass as the replacement, and the answer
      the user already read is lost from the transcript.
      `phase: "tool_progress"` is a streaming tool's step line, `id` the
      tool_use id it belongs to; lines with an id are never rate limited (the
      first creates the step a consumer renders, each one is a step the user
      must see; a tool emits a handful per run), `phase: "tool_done"` closes
      that step and carries `ok` and `eta_seconds`.
      `phase: "tool_peek"` — the live tail of what a streaming tool is
      writing, each one replacing the last, an empty `message` clearing it —
      does NOT appear on this wire: `ToolRegistry.dispatch_tool` relays it
      only to a host that declared `ChatSessionConfig.live_tool_peek`, and
      the pod does not. A consumer that meets it anyway (an older pod, a
      host that opted in later) should drop it unless it renders a live tail.
      `phase: "model_wait"` says a model call is open and has sent nothing
      the wire carried: `message` reads "Waiting for the model (2m 40s)", or
      "The model is still writing (2m 40s)" when the call produced output the
      wire does not carry, and `eta_seconds` is how long the call has been
      open; `id` and `ok` are null. The heartbeat task writes it outside the
      rate limit, at most once per 20 s of otherwise quiet wire, and only
      while the session reports a call waiting on the provider. A tool, a
      cell or an open question reports none, so they still go quiet. A
      consumer shows it as a still-working line and does not save it.
  {"kind": "memory_forget", "entries": [{"text", "scope"}]}  - pre-terminal,
      right before `memory`; the saved entries the `forget` tool matched this
      turn (MemoryForgetEntry). `text` is the entry's text in the form
      anton.core.memory.hippocampus.normalize_entry_text gives it, and `scope`
      is the tier the pod found it in, global or project. Nothing is deleted
      pod-side: cowork removes each entry of that tier whose normalized text
      equals `text`, under its own access checks, which may refuse. It comes
      before `memory` so the removal applies to memory as the turn found it:
      a matching earlier save is cancelled in the pod. A later save
      stays saved. Omitted when the turn matched no stored entry, when the request
      set `memory_writable` to false, and on failure.
  {"kind": "memory", "entries": [...]}  - pre-terminal; cowork persists these.
      Never sent when the request set `memory_writable` to false.
  {"kind": "skill", "entries": [...]}   - pre-terminal; skill drafts the agent
      built this turn, as [{"slug", "files": {name: text}}]. Staged only: cowork
      surfaces a card and the user saves it, so nothing reaches the skill store.
  {"kind": "connector", "entries": [...]}  - pre-terminal; connector templates
      the agent built this turn with `create_connector_draft`, at most 3, each
      as `ConnectorDraft.to_dict()`. Sent only when the request set
      `connector_drafts`. Staged only: cowork shows a card the user saves.
  {"kind": "site_lessons", "entries": [{"site", "text", "base"}]}  -
      pre-terminal; the site lessons files this turn's writer changed, one
      entry per site with the whole new text. `base` is the sha256 hex of the
      stored text the writer built from, null when there was no file. Sent
      only when the request set `site_lessons` with `write` true and the pod
      has the lessons mount. cowork checks every new line again and stores a
      file only while its stored text still has that hash.
  {"kind": "history", "rows": [...]}  - pre-terminal; this turn's tool
      block-rows as [{"role", "content"}], where content holds only tool_use
      (assistant) or tool_result (user) blocks. For a turn that did not
      compact, cowork persists them as their own hidden `messages` rows so the
      NEXT turn's history replays a valid tool_use -> tool_result sequence.
      Sent after a mid-turn compaction or hard truncation too: the rows come
      from `ChatSession.turn_messages()`, which still holds the messages the
      swap folded out of history. For such a turn, cowork-server since
      mindsdb/cowork-server#712 reads the rows for figure sources and stores
      none, so the next turn replays that turn text-only; older servers store
      them. Omitted when the turn used no tools, and on failure, in which case
      that turn replays text-only.
  {"kind": "compaction", "summary": "...", "covered_through": N}  - pre-terminal;
      this turn folded the first N messages of the REQUEST's `history` into
      `summary`. cowork saves both and seeds `summary` + the uncovered tail next
      turn, instead of resending (and re-summarizing) the whole conversation.
      Sent before `history` above when both apply. `covered_through` counts
      only seeded messages, never this turn's own. The summary text may still
      describe rows this turn also sends in full under `history`. Omitted on
      failure too: the next turn re-seeds the same history and compacts it
      again.
  {"kind": "ask_user", "id", "prompt", "options": [{"value", "label",
      "detail"}], "select", "allow_custom", "timeout_s", "summary"?}  -
      interactive turns only: a question the turn is now blocked on. Never
      rate limited. `summary` is present only on an approval card that has
      one: the card's change in one line.
  {"kind": "ask_user_answered", "id", "status", "values", "text",
      "answer_id"}  - retires that question. `answer_id` names the stdin answer
      that closed it (a Skip too, with status "cancelled"); null on timeout or
      error.
  {"kind": "ask_user_answer_rejected", "id", "answer_id", "reason"}  - a stdin
      answer that did not close its question; reason is invalid_option |
      not_found | already_answered. The question stays open on invalid_option.
  {"kind": "addon", "type": "response.addon", "addon_id", "state", ...}  - what
      happened to a message the user added mid-task (stdin `addon` lines
      below); any turn, never rate limited. `addon_id` is the stdin line's.
      The controller relays it as a `turn_step` (step "addon"), the way it
      relays the ask_user kinds; an older controller drops it.
      {"kind": "addon", "type": "response.addon", "state": "ready"}  - exactly
      this, no addon_id: emitted once at turn start, before any model call,
      and only when the stdin addon reader is active. From then on an
      `addon` line reaches the running turn; before it, one is refused.
      state "added" | "refused" (+ "text", "decided_by"): the verdict on an
      `addon` line. Refused when no turn is running yet or any more (a line
      that lands before the session is built is refused too, not buffered),
      or past the turn's limits: 20 added messages, 4000 characters each,
      64 KB in all. cowork-server then keeps the message as the next task.
      A repeat of a refused `addon_id` is refused again.
      state "read" (+ "text", "decided_by"): a model call that included it
      has completed. One that fails, or a turn cancelled first, leaves it
      unread, so it comes back as "returned".
      state "returned" (+ "text", "decided_by"): the turn ended before the
      model saw it; sent before the terminal event on every path (completed,
      failed, interrupted, ended on an unanswered question), so the host can
      run it as the next task.
      state "withdrawn" | "already_read" | "returned" (+ "request_id"): the
      verdict on an `addon_withdraw` line. "returned" when the message was
      already returned (it is the next task); "already_read" otherwise,
      including an unknown or refused id.
      An `addon` line repeating a known `addon_id` re-reports that message's
      current state rather than adding it twice.
  {"kind": "artifact_check", "type": "response.artifact_check", "check_id":
   "acheck:<hex>", "artifact_slug": "...", "timeout_s": N}  - ENG-4227, only
      when the request set `preview_checks`: the turn asks the host to reload
      the user's open preview of that artifact and report its errors. Answered
      by one `check_result` stdin line (below); no answer within timeout_s is
      "unverified". The controller must relay it (as a `turn_step`, step
      "artifact_check", like the ask_user kinds).
  {"kind": "host_tool_call", "call_id": "htool:<32 hex>", "tool": "...",
   "input": {...}}  - only for a tool the request listed in `host_tools`, and
      only when stdin is open: the turn asks the host to run that tool.
      Answered by `host_tool_progress` and `host_tool_result` stdin lines
      (below). The controller relays it as a `turn_step` (step
      "host_tool_call"). The host runs each call_id at most once.
  {"kind": "browser", "session_id": "...", "show": true}  - the browser tool
      opened (or reopened) the person's browser session. cowork shows the
      browser beside the chat, with a viewer link it mints with the person's
      own credential. The line carries no link and no key. `show` is present
      only when true: the agent asks cowork to open the browser pane now.
  {"kind": "web_sources", "tool_use_id", "query", "sources": [{"url", "title",
   "snippet", "published_date"}], "cited_urls": [...]}  - ENG-6076: pages a
      search found (`StreamWebSources`), for cowork to show under the step that
      searched. `tool_use_id` is the tool call or scratchpad cell that searched,
      or the provider's own search id for a native search inside a model call;
      null when unknown. At most 10 sources, snippets at most 300 characters;
      `cited_urls` are the URLs the model's text cited. Never rate limited,
      sent in order with the step events. The controller relays it as a
      `turn_step` (step "web_sources") once it lists the kind; an older
      controller or cowork-server drops it, and nothing else changes.
  {"kind": "turn_completed", "artifacts_touched": [slug, ...]}  - terminal
      success. `artifacts_touched` (ARTIFACTS_TOUCHED_KEY) is the sorted
      folder names of the artifacts this turn created or updated through its
      artifact tools, or edited by a scratchpad cell (the session's
      `artifacts_touched`); `[]` means the turn touched none. The list is what
      the tools and cells reported, not every write: a process a cell started
      that writes into an artifact after the cell returns goes unlisted.
      cowork-server reads it in `tracked_artifacts_from_reply` and then opens
      only the listed folders at turn end, plus the folders it queued a repair
      in and its `.locks` folder. The key is left out, and the host then
      diffs the whole artifacts folder, when the session keeps no such
      record, when a snapshot around a cell could not read the artifacts
      folder or an entry in it (`ChatSession.artifacts_touched_complete`),
      and when the list would name more than MAX_ARTIFACTS_TOUCHED (1,000)
      folders.
  {"kind": "turn_failed", "error": "..."}  - terminal failure (scrubbed string)
      `error` is "TypeName: message", so a consumer reads the failure's kind
      off the class name. A MindsHub billing stop that knows when its limit
      lifts adds `"reset_at": "<ISO-8601 instant with a UTC offset>"`; every
      other failure omits the key. A spent-budget stop whose gateway named the
      budget adds `"budget_scope": "<org|workspace|api_key|team|user|all_members|...>"`
      the same way, `"budget_period": "<day|month|year>"` when it named one, and
      `"budget_model": "<alias>"` for a budget on one model. A spent plan
      window (`WindowAllowanceExhaustedError`) adds `"window": "<5h|7d>"` when
      the gateway named it, and a model outside the plan's tier
      (`ModelNotInTierError`) adds `"required_tier": "<plus|pro|...>"` likewise.
      Either of those two adds `"balance_use": "off"` when the subscriber turned
      off using their balance beyond the plan.

The tool/round step kinds the controller relays unchanged as `turn_step` are
not spelled out above: `tool_start`, `tool_end`, `tool_result`, `compacted`,
`round_end`, `turn_ended` ({"ended_by": "..."}, sent before the terminal
event when a turn handed back early) and `served_models`
({"kind": "served_models", "calls": [[role, requested, served], ...]}, ENG-5543:
the model each call asked for and the one that answered, oldest first and a
repeated triple kept once, sent before `turn_ended` or the terminal event; left
out when no call named an answering model and after a cancelled or failed turn).
A `heartbeat` only resets the controller's stall timer.
A `tool_result` with `action: "message"` is a tool's message to the user,
rendered as an agent message; the pod sends it only when the request set
`tool_messages`.
A request with `inline_visuals` set to true teaches the agent chart blocks,
inline artifacts and widgets, which the cowork UI draws in the reply.
A request with `proactive_mode` set to true adds the PROACTIVE NEXT STEPS rules
(ENG-5349); its optional `user_progress` object (artifacts_total,
artifacts_in_conversation, schedules_total, connectors_total, first_conversation,
plan) tells the agent what the person has done so far.
A request with `jev_decisions` set to false never asks Jev, MindsHub's
decision model, whether the agent finished: the organization opted out.
A request with `memory_writable` set to false keeps saved memory read-only
for the turn. cowork-server sends false when it would drop every save and
removal the turn sends: the user's memory is off or in mode "off", the turn
is a model comparison side, or it is an organization's channel turn with no
member. The pod then builds its Cortex in memory mode "off", as an
in-process turn does there: `memorize` and `forget` answer that nothing
changed, and no `memory` or `memory_forget` event goes out. The memory the
request carries is still recalled in the prompt, exactly as with true. A
missing field or a JSON `true` keeps memory writable, so a controller or
server that does not send it changes nothing; anything else reads as false.
A request with `jev_classify` set to false gives the agent no scratchpad
classify() or classify_yes_no(), which label texts with Jev.
A request with `web_search` set to false gives the agent no scratchpad
web_search(): the organization has zero data retention.
A request with `ui_locale` (a tag in `anton.core.llm.ui_locale.UI_LOCALE_NAMES`:
en, es, pt-BR, de, fr, it, ja, ko, zh-CN) tells the agent which
language the user's app is set to (ENG-4149); absent or unsupported adds nothing.
A request with `preview_policy` ({"version": 1, "static": {...}, "live_app":
{...}}, host lists per resource type) sets the hosts a web artifact may load
from; absent or malformed keeps the built-in jsDelivr policy. The first host in
`static.script_hosts` is the library host: it must serve jsDelivr's
`/npm/<package>@<version>/` layout, because every library URL, the deck
runtime and the pinned-data check are written against it.
A request with `brand` (an object: name, accent, background_light,
background_dark, font, radius, logo_data_uri, guidelines, house_style,
allowed_styles; all optional) builds artifacts in the organization's brand and
within its allowed styles (ENG-5738); a malformed key is dropped.

Answer lines on stdin (interactive turns only), one JSON object per line,
at most 64 KB:
  {"kind": "answer", "question_id", "answer_id", "values": [...], "text": "...",
   "skipped": false}

Addon lines on stdin (any turn, same 64 KB bound), ENG-4194:
  {"kind": "addon", "addon_id", "text", "decided_by"}  - hand the running turn
      a message (ChatSession.add_user_input); answered by an `addon` event
      with state "added" or "refused".
  {"kind": "addon_withdraw", "addon_id", "request_id"}  - take back one the
      model has not seen (ChatSession.withdraw_user_input); answered by an
      `addon` event with state "withdrawn", "already_read" or "returned".
  The model sees each added message as a separate text block (never inside a
  tool result), wrapped in <user_addition id="..."> with a marker drawn per
  turn; any user_addition tag inside the text is stripped.
Check lines on stdin (requests with `preview_checks`, same 64 KB bound), ENG-4227:
  {"kind": "check_result", "check_id": "acheck:<hex>", "body": {"status":
   "passed" | "failed" | "unavailable", "errors": [{type, message, file, line,
   url}], "ms": N} | null}  - the answer to an `artifact_check` event; null or
      "unavailable" (no preview open, timed out) reads as unverified. A line for
      no pending check is ignored; pending checks resolve as unanswered when
      stdin closes or the turn ends.
Host tool lines on stdin (requests with `host_tools`, same 64 KB bound):
  {"kind": "host_tool_progress", "call_id", "entry_id", "text"}  - one step of
      a running call, shown on the tool's line; text at most 500 characters.
  {"kind": "host_tool_result", "call_id", "entry_id", "seq", "last", "ok",
   "text"}  - one part of the call's result; parts join in seq order once the
      `last` part and every part before it arrived. No complete result within
      the tool's timeout_s, stdin closing, or the turn ending reads as ok false
      with "The host did not answer. The call may have been applied; check
      its effect before retrying." A line for no pending call is ignored.
A stdin line of any other kind, or a malformed one, is logged and skipped.
"""

from __future__ import annotations

import json
import logging
import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict

from anton.core.artifacts.preview_policy import DEFAULT as DEFAULT_PREVIEW_POLICY, PreviewPolicy, parse_preview_policy
from anton.core.browser.config import BrowserConfig
from anton.core.tools.skill_format import validate_name

logger = logging.getLogger(__name__)

TURN_PROTOCOL_VERSION = 1
DATASOURCE_PROTOCOL_VERSION = 1
CUSTOM_API_PROTOCOL_VERSION = 1
MAX_DATASOURCE_CONNECTIONS = 100
#: The most custom API connections one turn carries; cowork-server holds the
#: same cap.
MAX_CUSTOM_API_CONNECTIONS = 25
#: The connector id rule anton's draft parser applies, and auth's longest
#: connection name: a block outside them did not come from those writers.
_CUSTOM_CONNECTOR_ID = re.compile(r"[a-z][a-z0-9_]{1,40}")
_CUSTOM_NAME_MAX = 128
_REQUIRED_REF_KEYS = frozenset({"connection_id", "credential_version"})
# For the prompt only. cowork-server's queue check allows the same three.
_OPTIONAL_REF_KEYS = frozenset({"label", "engine", "shared"})
_ENGINE_PATTERN = re.compile(r"[a-z][a-z0-9_]{0,31}")
#: Auth caps a connection's name at this many characters; the prompt keeps the same bound.
MAX_CONNECTION_LABEL_LEN = 128

CUSTOM_MCP_PROTOCOL_VERSION = 1
#: The most custom MCP connections one turn carries; auth holds the same cap per member.
MAX_CUSTOM_MCP_CONNECTIONS = 25
#: auth's published limits on one stored tool definition (custom-mcp-limits-v1.json).
#: A definition past any of them did not come from auth's usable rule.
CUSTOM_MCP_MAX_TOOL_NAME_LENGTH = 42
CUSTOM_MCP_MAX_SCHEMA_DEPTH = 32
CUSTOM_MCP_MAX_TOOL_BYTES = 16384
#: auth's limits on a whole block: tools across every connection, and the UTF-8 bytes of their stored texts.
#: Past either, the provider can refuse every request in the turn.
CUSTOM_MCP_MAX_SWITCHED_ON_TOOLS = 100
CUSTOM_MCP_MAX_MEMBER_CEILING_BYTES = 262144
#: auth draws every custom MCP connection name in this form.
_CUSTOM_MCP_CONNECTION_NAME = re.compile(r"cm-[0-9a-f]{32}")
_CUSTOM_MCP_TOOL_NAME = re.compile(r"[A-Za-z0-9_-]+")
_CUSTOM_MCP_CONNECTION_KEYS = frozenset({"connection_id", "name", "label", "credential_version", "tools"})
_CUSTOM_MCP_DEFINITION_KEYS = frozenset({"name", "description", "input_schema"})
# auth's refused default-ignorable, format and control characters: text the member cannot see but a model reads.
_CUSTOM_MCP_INVISIBLE = re.compile(
    r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f"
    r"\u061c\u17b4\u17b5\u200b\u200e\u200f\u202a-\u202e\u2060-\u206f"
    r"\u3164\ufeff\uffa0\ufff0-\ufffb"
    r"\U00013430-\U0001343f\U0001bca0-\U0001bca3\U0001d173-\U0001d17a"
    r"\U000e0000-\U000e00ff\U000e01f0-\U000e0fff]"
)
# auth's other invisible marks, used in emoji and writing systems. Each must follow a character outside the
# group, so marks cannot pile up into a hidden run; the one pair allowed is a selector then a joiner.
_CUSTOM_MCP_JOINERS = r"\u200c\u200d"
_CUSTOM_MCP_SELECTORS = r"\u180b-\u180d\u180f\ufe00-\ufe0f\U000e0100-\U000e01ef"
_CUSTOM_MCP_OTHER_MARKS = r"\u00ad\u034f\u115f\u1160\u180e"
_CUSTOM_MCP_MARKS = _CUSTOM_MCP_JOINERS + _CUSTOM_MCP_SELECTORS + _CUSTOM_MCP_OTHER_MARKS
_CUSTOM_MCP_MARK_OUT_OF_PLACE = re.compile(
    rf"^[{_CUSTOM_MCP_MARKS}]"
    rf"|[{_CUSTOM_MCP_JOINERS}{_CUSTOM_MCP_OTHER_MARKS}][{_CUSTOM_MCP_MARKS}]"
    rf"|[{_CUSTOM_MCP_SELECTORS}][{_CUSTOM_MCP_SELECTORS}{_CUSTOM_MCP_OTHER_MARKS}]"
)
# A supplementary variation selector names a form of a unified CJK ideograph and must follow one:
# Unicode 18.0's Unified_Ideograph code points, so an unassigned or compatibility character is no base.
_CUSTOM_MCP_UNIFIED_IDEOGRAPHS = (
    r"\u3400-\u4dbf\u4e00-\u9fff\ufa0e\ufa0f\ufa11\ufa13\ufa14\ufa1f\ufa21\ufa23\ufa24\ufa27-\ufa29"
    r"\U00020000-\U0002a6df\U0002a700-\U0002b81e\U0002b820-\U0002cead\U0002ceb0-\U0002ebe0"
    r"\U0002ebf0-\U0002ee5d\U00030000-\U0003134a\U00031350-\U00033479"
)
_CUSTOM_MCP_STRAY_IDEOGRAPH_SELECTOR = re.compile(rf"(?<![{_CUSTOM_MCP_UNIFIED_IDEOGRAPHS}])[\U000e0100-\U000e01ef]")
# A Korean filler standing for the missing part of a syllable that shows a letter reads as that letter:
# U+115F before a vowel jamo, and U+115F U+1160 before a final consonant jamo.
_CUSTOM_MCP_HANGUL_FILLED = re.compile(
    r"\u115f(?=[\u1161-\u11a7\ud7b0-\ud7c6])|\u115f\u1160(?=[\u11a8-\u11ff\ud7cb-\ud7fb])"
)
_JSON_SCHEMA_TYPES = frozenset({"array", "boolean", "integer", "null", "number", "object", "string"})

# The `turn_completed` key that names the artifact folders the turn touched.
# scratchpad-controller's `scratchpad_controller/anton_turn.py` relays it and
# cowork-server's `cowork/services/task_objects.py` reads it, under the same name.
ARTIFACTS_TOUCHED_KEY = "artifacts_touched"
# The most folder names that list carries. The entrypoint leaves out a longer
# list; scratchpad-controller's `anton_turn.py` relays none and cowork-server's
# `tracked_artifacts_from_reply` (`cowork/services/task_objects.py`) reads one
# as absent, both against the same cap.
MAX_ARTIFACTS_TOUCHED = 1000


def _is_version(value: object, expected: int) -> bool:
    """Whether ``value`` is the JSON integer ``expected``, and not merely equal to it.

    `True == 1` and `1.0 == 1`, and `int(1.9)` is 1, so an equality check or a
    coercion reads an envelope that is not this version as if it were, then
    parses it with this version's schema and drops whatever else it carried.
    """
    return not isinstance(value, bool) and isinstance(value, int) and value == expected


@dataclass(frozen=True)
class DatasourceConnectionRefV1:
    connection_id: int
    credential_version: int
    #: The name the user gave the connection, already safe for one prompt line.
    label: str | None = None
    #: Auth's connector id for the connection, such as ``postgres``.
    engine: str | None = None
    #: Another member manages it and shared it with this person, who can only read it.
    shared: bool = False


@dataclass(frozen=True)
class DatasourceBlockV1:
    protocol_version: int
    connections: tuple[DatasourceConnectionRefV1, ...]


def _parse_datasource_block(value: object) -> DatasourceBlockV1 | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("datasource must be an object")
    if set(value) != {"protocol_version", "connections"}:
        raise ValueError("datasource contains unsupported fields")
    if not _is_version(value.get("protocol_version"), DATASOURCE_PROTOCOL_VERSION):
        raise ValueError("unsupported datasource protocol version")
    connections = value.get("connections")
    if not isinstance(connections, list) or not connections or len(connections) > MAX_DATASOURCE_CONNECTIONS:
        raise ValueError("datasource connections are invalid")
    refs: list[DatasourceConnectionRefV1] = []
    seen: set[int] = set()
    for connection in connections:
        if (
            not isinstance(connection, dict)
            or not _REQUIRED_REF_KEYS <= set(connection) <= _REQUIRED_REF_KEYS | _OPTIONAL_REF_KEYS
        ):
            raise ValueError("datasource connection reference is invalid")
        connection_id = connection.get("connection_id")
        credential_version = connection.get("credential_version")
        # Only a JSON true is sent; any other value means a writer we do not know.
        if "shared" in connection and connection["shared"] is not True:
            raise ValueError("datasource connection reference is invalid")
        if (
            isinstance(connection_id, bool)
            or not isinstance(connection_id, int)
            or connection_id < 1
            or isinstance(credential_version, bool)
            or not isinstance(credential_version, int)
            or credential_version < 1
            or connection_id in seen
        ):
            raise ValueError("datasource connection reference is invalid")
        seen.add(connection_id)
        refs.append(
            DatasourceConnectionRefV1(
                connection_id,
                credential_version,
                label=_usable_label(connection.get("label")),
                engine=_usable_engine(connection.get("engine")),
                shared="shared" in connection,
            )
        )
    return DatasourceBlockV1(DATASOURCE_PROTOCOL_VERSION, tuple(refs))


@dataclass(frozen=True)
class CustomApiConnectionRefV1:
    """One custom API connection the turn may call: auth's id and the member's own names, never a value."""

    connection_id: int
    connector_id: str
    name: str
    credential_version: int


@dataclass(frozen=True)
class CustomApiBlockV1:
    """The member's custom API connections for this turn, by auth id and with their own names."""

    protocol_version: int
    connections: tuple[CustomApiConnectionRefV1, ...]


def _positive_int(value: object) -> bool:
    """Whether ``value`` is an int of 1 or more, booleans excluded."""
    return not isinstance(value, bool) and isinstance(value, int) and value >= 1


def _custom_api_connection(connection: object) -> CustomApiConnectionRefV1 | None:
    """One connection reference, or None when it is not exactly the producer's shape."""
    if not isinstance(connection, dict) or set(connection) != {
        "connection_id", "connector_id", "name", "credential_version",
    }:
        return None
    if (
        not _positive_int(connection["connection_id"])
        or not _positive_int(connection["credential_version"])
        or not isinstance(connection["connector_id"], str)
        or not _CUSTOM_CONNECTOR_ID.fullmatch(connection["connector_id"])
        or not isinstance(connection["name"], str)
        or not connection["name"]
        or len(connection["name"]) > _CUSTOM_NAME_MAX
    ):
        return None
    return CustomApiConnectionRefV1(
        connection["connection_id"], connection["connector_id"], connection["name"], connection["credential_version"],
    )


def _custom_api_refs(value: object) -> tuple[CustomApiConnectionRefV1, ...] | str:
    """The block's connection refs, or a fixed phrase that names why ``value`` is not a version 1 block."""
    if not isinstance(value, dict):
        return "not an object"
    if set(value) != {"protocol_version", "connections"}:
        return "missing or unsupported top-level keys"
    if not _is_version(value["protocol_version"], CUSTOM_API_PROTOCOL_VERSION):
        return "unsupported protocol version"
    connections = value["connections"]
    if not isinstance(connections, list) or not connections or len(connections) > MAX_CUSTOM_API_CONNECTIONS:
        return "invalid connection list"
    refs = [_custom_api_connection(connection) for connection in connections]
    if None in refs or len({ref.connection_id for ref in refs}) != len(refs):
        return "invalid connection reference"
    return tuple(refs)


def _parse_custom_api_block(value: object, conversation_id: str) -> CustomApiBlockV1 | None:
    """Parse the optional ``custom_api`` block, or drop it.

    Input: the raw block and the request's conversation id. Output: the parsed block,
    or None when it is absent or unusable. A rejected block logs one line naming the
    reason and the conversation id, never a value, and the turn goes on exactly as if
    the block were absent. No other side effects.
    """
    if value is None:
        return None
    refs = _custom_api_refs(value)
    if isinstance(refs, str):
        logger.warning(
            "custom_api block dropped: %s",
            refs,
            extra={"event": "custom_api_dropped", "reason": refs, "conversation_id": conversation_id},
        )
        return None
    return CustomApiBlockV1(CUSTOM_API_PROTOCOL_VERSION, refs)


@dataclass(frozen=True)
class CustomMcpToolV1:
    """One switched-on tool of a member's custom MCP server, as auth stored its definition."""

    name: str
    description: str
    input_schema: dict


@dataclass(frozen=True)
class CustomMcpConnectionV1:
    """One custom MCP connection the turn may call, by auth id, with its switched-on tools.

    ``label`` is the member's name for the server, cleaned for one line, and is
    used in error messages only. No token or server address crosses.
    """

    connection_id: int
    name: str
    label: str | None
    credential_version: int
    tools: tuple[CustomMcpToolV1, ...]


@dataclass(frozen=True)
class CustomMcpBlockV1:
    """The member's custom MCP connections for this turn."""

    protocol_version: int
    connections: tuple[CustomMcpConnectionV1, ...]


def _within_depth(text: str, limit: int) -> bool:
    """Whether no JSON object or array in ``text`` nests deeper than ``limit``.

    Counts brackets outside strings without parsing, so a text nested past any
    parser's recursion limit is refused before it reaches one. No side effects.
    """
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > limit:
                return False
        elif ch in "}]":
            depth -= 1
    return True


def _refuse_constant(name: str) -> float:
    """Refuse ``NaN`` and ``Infinity``, which no strict JSON text holds."""
    raise ValueError("not a finite number")


def _finite_float(text: str) -> float:
    """A JSON number as a float, refused when it overflows to infinity."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("not a finite number")
    return value


def _holds_unclean_text(value: object) -> bool:
    """Whether any string or key inside ``value`` breaks auth's text rule.

    That is: it holds ``\\u0000``, a refused or misplaced invisible mark, or does not
    encode as UTF-8. An escaped lone surrogate passes the size step as ASCII and
    decodes to text no request can encode. The parser has bounded the depth.
    """
    if isinstance(value, str):
        if "\x00" in value or _CUSTOM_MCP_INVISIBLE.search(value):
            return True
        if _CUSTOM_MCP_MARK_OUT_OF_PLACE.search(_CUSTOM_MCP_HANGUL_FILLED.sub("\u1100", value)):
            return True
        if _CUSTOM_MCP_STRAY_IDEOGRAPH_SELECTOR.search(value):
            return True
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return True
        return False
    if isinstance(value, dict):
        return any(_holds_unclean_text(key) or _holds_unclean_text(item) for key, item in value.items())
    if isinstance(value, list):
        return any(_holds_unclean_text(item) for item in value)
    return False


def _known_schema_type(value: object) -> bool:
    """Whether ``value`` is a JSON Schema ``type``: one type name, or a non-empty list of distinct ones."""
    if isinstance(value, str):
        return value in _JSON_SCHEMA_TYPES
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(item, str) and item in _JSON_SCHEMA_TYPES for item in value)
        and len(set(value)) == len(value)
    )


def _misshapen_schema(schema: object) -> bool:
    """Whether ``schema``, or a schema under its ``properties`` or ``items``, is not a schema or names an unknown type.

    A narrow part of auth's metaschema check, which needs a JSON Schema validator
    anton does not declare. The parser has bounded the depth. No side effects.
    """
    if isinstance(schema, bool):
        return False
    if not isinstance(schema, dict):
        return True
    if "type" in schema and not _known_schema_type(schema["type"]):
        return True
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        return True
    subschemas = list(properties.values())
    if "items" in schema:
        subschemas.append(schema["items"])
    return any(_misshapen_schema(subschema) for subschema in subschemas)


def _custom_mcp_tool(text: object) -> CustomMcpToolV1 | None:
    """One stored definition parsed from its text, or None when it breaks a published limit.

    Size in UTF-8 bytes first, then depth by a bracket scan, and only then the
    parse, so no parse recurses past the depth limit. The text wraps the schema
    in one more object, hence one more level than the schema's own limit. A text
    that does not encode, or does not parse, raises ``ValueError`` or
    ``RecursionError`` and reads as unusable either way. After the parse, the
    name and the schema's shape are held to auth's usable rule. No side effects.
    """
    if not isinstance(text, str):
        return None
    try:
        if len(text.encode("utf-8")) > CUSTOM_MCP_MAX_TOOL_BYTES:
            return None
        if not _within_depth(text, CUSTOM_MCP_MAX_SCHEMA_DEPTH + 1):
            return None
        definition = json.loads(text, parse_constant=_refuse_constant, parse_float=_finite_float)
    except (ValueError, RecursionError):
        return None
    if not isinstance(definition, dict) or set(definition) != _CUSTOM_MCP_DEFINITION_KEYS:
        return None
    name, description, schema = definition["name"], definition["description"], definition["input_schema"]
    # auth validates the whole schema against the 2020-12 metaschema before storing it;
    # this is a second line on the top level, properties and items only.
    if (
        not isinstance(name, str)
        or not _CUSTOM_MCP_TOOL_NAME.fullmatch(name)
        or name.startswith("_")
        or "__" in name
        or len(name) > CUSTOM_MCP_MAX_TOOL_NAME_LENGTH
        or not isinstance(description, str)
        or not isinstance(schema, dict)
        or schema.get("type") != "object"
        or not isinstance(schema.get("properties", {}), dict)
        or {"anyOf", "oneOf", "allOf"} & set(schema)
        or _misshapen_schema(schema)
        or _holds_unclean_text(definition)
    ):
        return None
    return CustomMcpToolV1(name, description, schema)


def _custom_mcp_connection(connection: object) -> CustomMcpConnectionV1 | None:
    """One connection with its parsed tools, or None when any part is not the producer's shape."""
    if not isinstance(connection, dict) or set(connection) != _CUSTOM_MCP_CONNECTION_KEYS:
        return None
    texts = connection["tools"]
    if (
        not _positive_int(connection["connection_id"])
        or not _positive_int(connection["credential_version"])
        or not isinstance(connection["name"], str)
        or not _CUSTOM_MCP_CONNECTION_NAME.fullmatch(connection["name"])
        or not isinstance(connection["label"], str)
        or not isinstance(texts, list)
        or not texts
    ):
        return None
    tools = [_custom_mcp_tool(text) for text in texts]
    if None in tools or len({tool.name for tool in tools}) != len(tools):
        return None
    return CustomMcpConnectionV1(
        connection["connection_id"],
        connection["name"],
        _usable_label(connection["label"]),
        connection["credential_version"],
        tuple(tools),
    )


def _custom_mcp_connections(value: object) -> tuple[CustomMcpConnectionV1, ...] | str:
    """The block's connections, or a fixed phrase that names why ``value`` is not a version 1 block."""
    if not isinstance(value, dict):
        return "not an object"
    if set(value) != {"protocol_version", "connections"}:
        return "missing or unsupported top-level keys"
    if not _is_version(value["protocol_version"], CUSTOM_MCP_PROTOCOL_VERSION):
        return "unsupported protocol version"
    connections = value["connections"]
    if not isinstance(connections, list) or not connections or len(connections) > MAX_CUSTOM_MCP_CONNECTIONS:
        return "invalid connection list"
    parsed = [_custom_mcp_connection(connection) for connection in connections]
    if (
        None in parsed
        or len({ref.connection_id for ref in parsed}) != len(parsed)
        or len({ref.name for ref in parsed}) != len(parsed)
    ):
        return "invalid connection or tool definition"
    texts = [text for connection in connections for text in connection["tools"]]
    if len(texts) > CUSTOM_MCP_MAX_SWITCHED_ON_TOOLS:
        return "too many tools"
    if sum(len(text.encode("utf-8")) for text in texts) > CUSTOM_MCP_MAX_MEMBER_CEILING_BYTES:
        return "tool definitions too large"
    return tuple(parsed)


def _parse_custom_mcp_block(value: object, conversation_id: str) -> CustomMcpBlockV1 | None:
    """Parse the optional ``custom_mcp`` block, or drop it whole.

    Input: the raw block and the request's conversation id. Output: the parsed block,
    or None when it is absent or any part of it is unusable. A rejected block logs one
    line naming the reason and the conversation id, never a definition, and the turn
    goes on exactly as if the block were absent. No other side effects.
    """
    if value is None:
        return None
    connections = _custom_mcp_connections(value)
    if isinstance(connections, str):
        logger.warning(
            "custom_mcp block dropped: %s",
            connections,
            extra={"event": "custom_mcp_dropped", "reason": connections, "conversation_id": conversation_id},
        )
        return None
    return CustomMcpBlockV1(CUSTOM_MCP_PROTOCOL_VERSION, connections)


def _usable_label(value: object) -> str | None:
    """The connection's name as one clean prompt line, or ``None`` when nothing usable is left.

    Spaces of any kind become a plain space and other non-printable characters go, so a
    name cannot start a new prompt line. cowork-server sends the name as the user typed it,
    so this is the only place it is cleaned.
    """
    if not isinstance(value, str):
        return None
    spaced = "".join(" " if unicodedata.category(ch) == "Zs" else ch for ch in value)
    cleaned = "".join(ch for ch in spaced if ch.isprintable()).strip()
    cleaned = cleaned[:MAX_CONNECTION_LABEL_LEN].strip()
    return cleaned or None


def _usable_engine(value: object) -> str | None:
    """Auth's connector id if it has the shape of one, else ``None``.

    A name is only a hint for the model, so an odd value is dropped rather
    than failing the turn. ``fullmatch``, so a trailing newline does not pass.
    """
    if isinstance(value, str) and _ENGINE_PATTERN.fullmatch(value):
        return value
    return None


class TurnSkillEntry(BaseModel):
    """One skill in a turn's ``skills`` block, which keys it by its slug.

    cowork-server sends ``{"files": {relpath: text}, "always_on": true}`` and
    leaves ``always_on`` out, or false, for a skill the agent recalls on demand.
    Frozen, so no field of a parsed entry can be reassigned: staging and the
    always-on prompt section read the same one.
    """

    model_config = ConfigDict(frozen=True)

    #: Each file of the skill's folder, by its path inside that folder
    #: (``SKILL.md``, ``references/recipe.md``), to its text.
    files: dict[str, str]
    #: True also puts the skill's SKILL.md body into every turn's prompt.
    always_on: bool = False


class MemoryForgetEntry(BaseModel):
    """One saved memory entry a ``memory_forget`` event asks cowork to remove.

    ``text`` is the entry's own text as normalize_entry_text gives it
    (anton/core/memory/hippocampus.py), the form cowork-server compares its
    saved entries in. ``scope`` is the tier the pod found the entry in, so
    cowork removes it there and nowhere else.
    """

    model_config = ConfigDict(frozen=True)

    text: str
    scope: Literal["global", "project"]


def parse_turn_skills(value: object) -> dict[str, TurnSkillEntry] | None:
    """The request's ``skills`` block as entries by slug, or None when it is absent.

    The block is untrusted wire data, so no part of it fails the turn. A block
    that is not an object names no skills. An entry is dropped when its slug is
    not a valid skill name (with a warning) or its value is not an object.
    Inside an entry, ``files`` that is not an object reads as no files, a file
    whose path or text is not a string is dropped, and only a JSON ``true``
    turns ``always_on`` on. A path that escapes the skill's folder is dropped
    where the pod writes the files (``session._stage_skills``).

    None and ``{}`` stay apart: ``{}`` names no skills, and only an absent block
    lets the pod take the rollout fallback described at
    ``session._SKILLS_ROOT_ENV``.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        return {}
    entries: dict[str, TurnSkillEntry] = {}
    for slug, raw in value.items():
        if not _is_skill_name(slug):
            logger.warning("skills: dropping invalid slug %r", slug)
            continue
        if not isinstance(raw, dict):
            continue
        files = raw.get("files")
        entries[slug] = TurnSkillEntry(
            files={
                rel: text
                for rel, text in (files.items() if isinstance(files, dict) else ())
                if isinstance(rel, str) and isinstance(text, str)
            },
            always_on=raw.get("always_on") is True,
        )
    return entries


def _is_skill_name(slug: object) -> bool:
    if not isinstance(slug, str):
        return False
    try:
        validate_name(slug)
    except ValueError:
        return False
    return True


#: The per-task limits a request may set, with the lowest value each accepts.
#: A turn-token or turn-seconds limit of 0 means no limit to anton, so it is
#: refused here: a producer bug must not turn the limit off.
TURN_LIMIT_MINIMUMS = {
    "max_tool_rounds": 1, "max_continuations": 0, "max_turn_tokens": 1, "max_turn_seconds": 1,
}


def _parse_limits(value: object, conversation_id: str) -> dict[str, int]:
    """The usable limits in a request's ``limits`` block.

    Keeps known names with integer values at or above their minimum and drops
    the rest, so one bad value leaves that limit at the pod's default instead of
    failing the turn. Each drop is logged by name and reason, never by value:
    dropping in silence would look exactly like a controller that sent nothing.
    The name and reason go in log fields, not %-args, because the pod's
    formatter keeps only the static template of a call with args.
    """
    if value is None:
        return {}
    if not isinstance(value, dict):
        logger.warning(
            "cloud turn ignoring a limits block that is not an object",
            extra={
                "event": "turn_limits_ignored",
                "reason": "limits_block_not_an_object",
                "conversation_id": conversation_id,
            },
        )
        return {}
    limits: dict[str, int] = {}
    for name, limit in value.items():
        if name not in TURN_LIMIT_MINIMUMS:
            # An unknown name is not echoed: it comes off the wire.
            reason = "unknown_limit"
        elif not isinstance(limit, int) or isinstance(limit, bool):
            reason = f"{name}_not_an_integer"
        elif limit < TURN_LIMIT_MINIMUMS[name]:
            reason = f"{name}_below_minimum"
        else:
            limits[name] = limit
            continue
        logger.warning(
            "cloud turn ignoring a limit",
            extra={"event": "turn_limit_ignored", "reason": reason, "conversation_id": conversation_id},
        )
    return limits


#: A host tool's name; cowork-server and the controller hold the same rule.
_HOST_TOOL_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")
DEFAULT_HOST_TOOL_TIMEOUT_S = 60
MAX_HOST_TOOL_TIMEOUT_S = 120


@dataclass(frozen=True)
class HostToolSpecV1:
    """One tool the host runs for this turn; the pod only forwards its calls."""

    name: str
    description: str
    input_schema: dict
    #: Added to the system prompt the way ``ToolDef.prompt`` is.
    prompt: str | None = None
    timeout_s: int = DEFAULT_HOST_TOOL_TIMEOUT_S
    #: The tool waits until the agent recalls this skill, as ``ToolDef.unlock_skill``.
    #: The host sends that skill in the turn's ``skills`` block, under this
    #: slug and with this frontmatter ``name``: the recall unlocks by the name.
    unlock_skill: str | None = None


def _host_tool_spec(entry: object) -> HostToolSpecV1 | str:
    """One ``host_tools`` entry as a spec, or a fixed phrase naming why it is malformed."""
    if not isinstance(entry, dict):
        return "entry_not_an_object"
    name = entry.get("name")
    if not isinstance(name, str) or not _HOST_TOOL_NAME.fullmatch(name):
        return "invalid_name"
    description = entry.get("description")
    if not isinstance(description, str) or not description.strip():
        return "invalid_description"
    input_schema = entry.get("input_schema")
    if not isinstance(input_schema, dict) or input_schema.get("type") != "object":
        return "invalid_input_schema"
    prompt = entry.get("prompt")
    if prompt is not None and not isinstance(prompt, str):
        return "invalid_prompt"
    timeout_s = entry.get("timeout_s")
    if timeout_s is None:
        timeout_s = DEFAULT_HOST_TOOL_TIMEOUT_S
    if not _positive_int(timeout_s) or timeout_s > MAX_HOST_TOOL_TIMEOUT_S:
        return "invalid_timeout"
    unlock_skill = entry.get("unlock_skill")
    if unlock_skill is not None and not _is_skill_name(unlock_skill):
        return "invalid_unlock_skill"
    return HostToolSpecV1(name, description, input_schema, prompt or None, timeout_s, unlock_skill)


def parse_host_tools(value: object, conversation_id: str) -> tuple[HostToolSpecV1, ...]:
    """The usable entries of a request's ``host_tools`` block, in order.

    Absent, null or empty means no host tools and logs nothing: the controller
    always sends the key, null when the host sent no block. A block that is not
    a list, a malformed entry, and a second entry with a name already taken are
    dropped, each with one warning that names the reason, never a value; the turn
    goes on with the rest. Names that clash with the turn's own tools are dropped
    later, where the turn's tool set is known (``session.py``).
    """
    if value is None:
        return ()
    if not isinstance(value, list):
        logger.warning(
            "cloud turn ignoring a host_tools block that is not a list",
            extra={
                "event": "host_tools_ignored",
                "reason": "host_tools_not_a_list",
                "conversation_id": conversation_id,
            },
        )
        return ()
    specs: list[HostToolSpecV1] = []
    seen: set[str] = set()
    for entry in value:
        spec = _host_tool_spec(entry)
        if isinstance(spec, HostToolSpecV1) and spec.name in seen:
            spec = "duplicate_name"
        if isinstance(spec, str):
            logger.warning(
                "cloud turn dropping a host tool",
                extra={"event": "host_tool_dropped", "reason": spec, "conversation_id": conversation_id},
            )
            continue
        seen.add(spec.name)
        specs.append(spec)
    return tuple(specs)


@dataclass
class TurnRequestV1:
    """One turn to run in the pod. Sent as a single JSON line on stdin."""

    protocol_version: int
    conversation_id: str
    input: str
    correlation_id: str | None = None
    #: Mount path the controller passes; the pod uses its own trusted mount and
    #: does not act on this value (kept for wire-compatibility). See session.py.
    workspace_path: str | None = None
    #: Optional model override; None uses the settings default.
    model: str | None = None
    #: DB-authoritative ordered history ({"role","content"} dicts). The pod never
    #: loads its own history; cowork-server owns persistence.
    history: list = field(default_factory=list)
    #: Optional per-turn LLM credential set by cowork ({"provider","api_key","base_url"},
    #: optionally "coding_model" and "image_model" — the user's image model, ENG-4024).
    #: MVP: always MindsHub (provider="minds-cloud"). None falls back to env settings.
    llm: dict | None = field(default=None, repr=False)
    #: Optional memory cowork resolved for this tenant: {"global": {slot: text},
    #: "project": {...}}, slot in profile|rules|lessons. Read-only in the pod.
    memory: dict | None = None
    #: Whether cowork-server keeps the saves and removals this turn sends.
    #: False builds the Cortex in memory mode "off", so `memorize` and `forget`
    #: answer read-only rather than report a change cowork drops; `memory` is
    #: still recalled. A missing field or a JSON `true` keeps it writable;
    #: anything else reads as False, as for `jev_decisions`.
    memory_writable: bool = True
    #: Optional skills cowork resolved for this turn's person and project:
    #: {slug: {"files": {relpath: text}, "always_on": true}}, kept as the JSON
    #: value; the session reads it through parse_turn_skills (TurnSkillEntry).
    #: When present (even ``{}``), it is the complete set of skills the turn may
    #: recall or list. The pod stages them into a fresh folder each turn and
    #: deletes that folder when the turn ends. It never writes skills back: a
    #: skill the agent builds goes out as a draft on the `skill` event above.
    #: ``"always_on": true`` (organization and team skills) also puts the
    #: skill's SKILL.md body into every turn's prompt, and omitted or false
    #: means recall only. A request without the block stages no skills, except
    #: for the rollout fallback described at session._SKILLS_ROOT_ENV.
    skills: dict | None = None
    #: Optional trace-attribution block cowork resolved for this turn:
    #: ``{"surface": "web", "cowork_server_version": ..., "install_channel": ...}``,
    #: plus ``user_id`` / ``organization_id`` (Keycloak UUIDs, ENG-2121) for the
    #: ``turn_completed`` analytics event.
    #: Observability only — nothing here may affect what the turn DOES.
    #:
    #: It has to travel because the pod cannot derive any of it: cowork-server is
    #: not installed in this image, and only the deployment knows which surface it
    #: serves. Without it a web turn is indistinguishable from a desktop one
    #: (ENG-1459), and ENG-1279's server version + install channel are absent too.
    #:
    #: Deliberately one open dict rather than N typed fields: every key otherwise
    #: needs declaring in three repos (cowork-server -> scratchpad-controller's
    #: allowlist -> here), so a block keeps the next key to two.
    trace: dict | None = None
    #: Optional turn-key OAuth credential set by cowork-server:
    #: {"turn_key": str, "connections": [{"engine", "name"}, ...]}. Absent or
    #: empty means no connectors for this turn — see cloud_turn/session.py's
    #: build_cloud_chat_session, which is the only place this is read.
    oauth: dict | None = field(default=None, repr=False)
    #: Optional verified datasource references: IDs and immutable versions, each with
    #: an optional ``label`` (the user's name for it) and ``engine`` (auth's connector
    #: id), which only the prompt reads. No capability or password crosses; the
    #: gateway is on the `llm` base URL's host.
    datasource: DatasourceBlockV1 | None = None
    #: Optional custom API connections of the member, by auth id: ``{"protocol_version": 1,
    #: "connections": [...]}``. No value. An unusable block reads as absent.
    custom_api: CustomApiBlockV1 | None = None
    #: Optional custom MCP connections of the member: ``{"protocol_version": 1,
    #: "connections": [{connection_id, name, label, credential_version, tools}]}``,
    #: each tool auth's stored definition as a string. No token or server address.
    #: Any unusable part drops the whole block, which then reads as absent.
    custom_mcp: CustomMcpBlockV1 | None = None
    #: Optional ISO 8601 creation time of the conversation, as cowork-server
    #: resolved it. The pod is new every turn and cannot derive this: history
    #: rows carry no timestamps. Without it the session dates the conversation
    #: from the pod's own clock, so the prompt says a three week old
    #: conversation started today and changes at every midnight.
    started_at: str | None = None
    #: Whether cowork-server can answer `ask_user` questions mid-turn (web UI
    #: turns). Only then does the pod register `ask_user` and keep reading
    #: answer lines from stdin. Anything but a JSON `true` reads as False, so a
    #: controller that does not know the field leaves every turn non-interactive.
    interactive: bool = False
    #: Whether the client watching this turn renders a tool's message to the
    #: user (a `tool_result` with `action: "message"`) as an agent message —
    #: the cowork UI does, channel bots do not. Without it the pod drops those
    #: messages and the tool hands the content to the agent instead. Anything
    #: but a JSON `true` reads as False.
    tool_messages: bool = False
    #: Whether the client watching this turn draws in-reply visuals (ENG-4684):
    #: chart blocks, inline artifacts and widgets. The cowork UI does; without
    #: it the session teaches none of them. Anything but a JSON `true` reads
    #: as False.
    inline_visuals: bool = False
    #: Proactive mode (ENG-5349): one short next-step offer after real work.
    #: Anything but a JSON `true` reads as False.
    proactive_mode: bool = False
    #: What the person has done so far, from cowork-server's records; read
    #: only with `proactive_mode`. Malformed fields are dropped in the session.
    user_progress: dict | None = None
    #: Whether the turn may ask Jev, MindsHub's decision model, whether the
    #: agent finished. A missing field or a JSON `true` keeps it on, so a
    #: controller that does not forward the field changes nothing; anything
    #: else turns it off, since a malformed opt-out must not read as consent.
    jev_decisions: bool = True
    #: Whether the agent's scratchpad may label texts with Jev through
    #: classify() and classify_yes_no(). Read like `jev_decisions`.
    jev_classify: bool = True
    #: Whether the agent's scratchpad offers web_search(); false under zero data
    #: retention. Read like `jev_decisions`.
    web_search: bool = True
    #: Whether this turn builds HTML artifacts as folders (ENG-5509): the
    #: host's setting, which sets `multi_file_artifacts` on the turn's
    #: settings. Anything but a JSON `true` reads as False, so a controller
    #: that does not forward it keeps single-file pages.
    multi_file_artifacts: bool = False
    #: The language the user's app is set to, a tag in
    #: `anton.core.llm.ui_locale.UI_LOCALE_NAMES` (en, es, pt-BR, de, fr, it,
    #: ja, ko, zh-CN), which cowork-server read from the app's
    #: X-Cowork-UI-Locale header (ENG-4149). The
    #: session validates it (`anton.core.llm.ui_locale`); absent, or a
    #: controller that does not forward it, leaves the prompt unchanged.
    ui_locale: str | None = None
    #: The organization's brand (ENG-5738): an object whose keys are all
    #: optional (name, accent, background_light, background_dark, font,
    #: radius, logo_data_uri, guidelines, house_style, allowed_styles).
    #: Passed on as sent (None when not an object), like `ui_locale`; the
    #: session reads it defensively (`artifacts.styles.brand.parse_brand`): a
    #: key of the wrong type, a colour that is not hex or an unknown style is
    #: dropped.
    brand: dict | None = None
    #: Whether the host answers `artifact_check` events with `check_result`
    #: stdin lines (the user's open artifact preview, ENG-4227). Only a JSON
    #: `true` turns it on: without a host that answers, every artifact edit
    #: would wait out the check's timeout for nothing.
    preview_checks: bool = False
    #: The hosts a web artifact may load from, which cowork-server owns:
    #: {"version": 1, "static": {...}, "live_app": {...}}, read by
    #: `parse_preview_policy`. Absent, malformed or another version keeps the
    #: built-in default, never a looser one.
    preview_policy: PreviewPolicy = DEFAULT_PREVIEW_POLICY
    #: Per-engine connector data cowork-server resolved for this turn:
    #: {engine: {"usage_notes": str}}. Rendered only for engines the turn's
    #: vault connects and, apart and as data, for the connector ids of the
    #: ``custom_api`` block. Absent when no connected engine has notes.
    connectors: dict | None = None
    #: Whether this turn may build connector templates with
    #: `create_connector_draft`, sent back on the `connector` event. Anything
    #: but a JSON `true` reads as False, so the tool stays off by default.
    connector_drafts: bool = False
    #: Optional reasoning effort the user picked for this turn. Applied to the
    #: planning model only; the name is passed to the provider uninterpreted.
    #: Absent, null, blank, or non-string keeps the configured default.
    reasoning_effort: str | None = None
    #: The MindsHub browser router, when cowork-server turned the browser on for
    #: this turn: {"base_url", "profile", "project"?, "decisions_proxy"?}, read
    #: by BrowserConfig.from_dict. The pod reaches the router with this turn's
    #: `llm` key. A block with a `token`, or with any address but the https
    #: router, is refused. Absent or malformed means no browser tool this turn.
    #: `decisions_proxy` ({"url", "model"}, no key) is cowork-server's route
    #: to the organization's own decision model, which the pod calls with the
    #: same `llm` key.
    browser: BrowserConfig | None = None
    #: The user's per-site lessons for the browser tool: {"write": bool}, sent
    #: when the user has "Learn from sites" on. The pod reads them from the
    #: read only mount at ANTON_CLOUD_SITE_LESSONS_ROOT and, with `write`
    #: true, reports changes on the `site_lessons` event. Anything but a dict
    #: with a bool `write` reads as None: no lessons this turn.
    site_lessons: dict | None = None
    #: The tenant's per-task limits cowork-server resolved: any of
    #: ``max_tool_rounds``, ``max_continuations``, ``max_turn_tokens``,
    #: ``max_turn_seconds``. Each one
    #: present replaces the pod's own default for this turn; an absent one (or
    #: an older controller that sends no block) leaves the default.
    limits: dict[str, int] = field(default_factory=dict)
    #: Tools the host runs for this turn, from the request's ``host_tools``
    #: block. Only a turn whose stdin is open offers them, one proxy tool each.
    #: Empty means none.
    host_tools: tuple[HostToolSpecV1, ...] = ()
    #: Engine and display name pairs excluded from this scheduled run.
    scheduled_excluded_connectors: tuple[tuple[str, str], ...] = ()
    scheduled: bool = False

    @staticmethod
    def from_json(raw: str) -> "TurnRequestV1":
        d = json.loads(raw)
        protocol_version = d["protocol_version"]
        if not _is_version(protocol_version, TURN_PROTOCOL_VERSION):
            raise ValueError("unsupported cloud turn protocol version")
        reasoning_effort = d.get("reasoning_effort")
        if not isinstance(reasoning_effort, str):
            reasoning_effort = ""
        return TurnRequestV1(
            protocol_version=protocol_version,
            conversation_id=str(d["conversation_id"]),
            input=str(d["input"]),
            correlation_id=(d.get("correlation_id") if isinstance(d.get("correlation_id"), str) else None),
            workspace_path=d.get("workspace_path"),
            model=d.get("model"),
            history=d.get("history") or [],
            llm=d.get("llm"),
            memory=d.get("memory"),
            memory_writable=d.get("memory_writable", True) is True,
            skills=d.get("skills"),
            # A controller too old to forward it simply yields None, which reads
            # as "no attribution" rather than failing the turn.
            trace=d.get("trace") if isinstance(d.get("trace"), dict) else None,
            # Same defensive isinstance check as trace, for the same reason.
            oauth=d.get("oauth") if isinstance(d.get("oauth"), dict) else None,
            datasource=_parse_datasource_block(d.get("datasource")),
            custom_api=_parse_custom_api_block(d.get("custom_api"), str(d["conversation_id"])),
            custom_mcp=_parse_custom_mcp_block(d.get("custom_mcp"), str(d["conversation_id"])),
            # The controller always sends the key and sends None when
            # cowork-server could not resolve it, so the guard does real work.
            started_at=(
                d.get("started_at") if isinstance(d.get("started_at"), str) else None
            ),
            interactive=d.get("interactive") is True,
            tool_messages=d.get("tool_messages") is True,
            inline_visuals=d.get("inline_visuals") is True,
            proactive_mode=d.get("proactive_mode") is True,
            user_progress=d.get("user_progress") if isinstance(d.get("user_progress"), dict) else None,
            jev_decisions=d.get("jev_decisions", True) is True,
            jev_classify=d.get("jev_classify", True) is True,
            web_search=d.get("web_search", True) is True,
            multi_file_artifacts=d.get("multi_file_artifacts") is True,
            ui_locale=d.get("ui_locale") if isinstance(d.get("ui_locale"), str) else None,
            brand=d.get("brand") if isinstance(d.get("brand"), dict) else None,
            preview_checks=d.get("preview_checks") is True,
            preview_policy=parse_preview_policy(d.get("preview_policy")),
            # Same defensive isinstance check as oauth/trace.
            connectors=(
                d.get("connectors") if isinstance(d.get("connectors"), dict) else None
            ),
            connector_drafts=d.get("connector_drafts") is True,
            reasoning_effort=reasoning_effort.strip() or None,
            browser=BrowserConfig.from_dict(d.get("browser")),
            site_lessons=_parse_site_lessons(d.get("site_lessons")),
            limits=_parse_limits(d.get("limits"), str(d["conversation_id"])),
            host_tools=parse_host_tools(d.get("host_tools"), str(d["conversation_id"])),
            scheduled=d.get("scheduled") is True,
            scheduled_excluded_connectors=_parse_scheduled_exclusions(d.get("scheduled_excluded_connectors")),
        )


def _parse_site_lessons(value: object) -> dict | None:
    if not isinstance(value, dict) or not isinstance(value.get("write"), bool):
        return None
    return {"write": value["write"]}


def _parse_scheduled_exclusions(value: object) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, list):
        return ()
    return tuple(dict.fromkeys(
        (entry["engine"], entry["name"])
        for entry in value
        if isinstance(entry, dict)
        and isinstance(entry.get("engine"), str) and entry["engine"]
        and isinstance(entry.get("name"), str) and entry["name"]
    ))
