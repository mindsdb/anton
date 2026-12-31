"""Root-cause classification for tool failures (ENG-1492).

Turns ENG-1276's per-failure ``ToolOutcome.reason`` into a **comparable key**,
so "is this the same wall as last time?" becomes a lookup instead of a guess.
This module only measures. Nothing here trips, hands back, or touches the
existing per-tool error streak — the control that consumes it is ENG-1531, and
it is deliberately not built until this has reported real numbers.

Why a key at all
----------------
The ENG-836 runaway ping-ponged ``pyodbc`` -> ``apt`` -> ``.deb`` -> ``pymssql``:
four approaches, four different error texts, **one wall** (no ODBC driver, no
root). Matching normalised error *text* would see four unrelated problems, which
is why the key has two levels — a ``class`` that collapses all four, and an
``identifier`` that keeps them apart when that matters.

The tiers are the safety argument
---------------------------------
Not the thresholds. A breaker keyed on repetition is one bad classification away
from interrupting an agent that is productively fixing its own bug, and the
2026-08-12 harvest showed the heaviest turns are *dominated* by exactly that:
UnicodeEncodeError, NameError, SyntaxError, AttributeError, PyCompileError. So
``self_inflicted`` failures are excluded **structurally** — they are counted, and
they can never become trip-eligible however often they repeat.

ENG-1286's original argument was that self-repair escapes because the error
changes on each attempt. That is probabilistic and fails exactly when an agent
retries the same broken line. This does not.

``transient`` is the same move for ENG-836's probe G (a 429 twice is not a wall),
and it closes a real gap: ENG-673's ``classify_transient`` lives in the LLM
clients and is unreachable from a tool outcome, so tiering by exception type buys
transient exclusion without building tool-level transient typing first.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

# Reused as a PURE FUNCTION. Deliberately not the ACC subsystem it lives in:
# `_acc_observe` returns early when ANTON_ACC_MODE == "off", and a signal that
# disappears when a memory feature flag flips is convention 9's state-gated trap.
from anton.core.memory.acc import _normalise_error_signature

TIER_SELF = "self_inflicted"
TIER_TRANSIENT = "transient"
TIER_WALL = "external_wall"
TIER_UNCLASSIFIED = "unclassified"

#: Only this tier may ever contribute to a trip. Everything else is measured and
#: ignored — see the module docstring for why that is structural, not a default.
TRIP_ELIGIBLE_TIERS = frozenset({TIER_WALL})

#: Wall classes that count on the EXACT rung only, never the coarse one.
#:
#: `missing_file` is genuinely ambiguous — a wrong path the agent invented is
#: self-inflicted, a missing binary is a wall — and the two are indistinguishable
#: from the error alone. The exact rung tells them apart by construction: the
#: same path three times is a wall, three different paths is an agent exploring.
#: Counting it on the coarse rung merges those, and worse, drowns real walls:
#: measured, five file probes plus the four-attempt ENG-836 dependency wall in
#: one turn emitted `max_class=5, top_class="missing_file"` — the wall this
#: whole ticket exists to see, masked by exploration.
#:
#: The cost, stated because ENG-1492 already accepted it: a genuine wall spread
#: over several paths (one missing ODBC install surfacing as three absent files)
#: scores 1 on both rungs and is invisible.
_EXACT_ONLY_CLASSES = frozenset({"missing_file"})

#: Classes `classify` returns as literals rather than through one of the tables
#: below — the runtime WORDS these failures instead of raising a mapped type,
#: so there is no exception name to look up. Named rather than inlined so
#: `ALL_CLASSES` is a real derivation: a consumer enumerating the vocabulary
#: from the tables alone silently misses them.
#:
#: `timeout` is the one that bites. It is reachable in production on every
#: scratchpad cell timeout (`backends/local.py` builds "Cell timed out after
#: {N}s total", which arrives here as the tool's `reason`) and appears in no
#: table, so a closed-set guard built from the tables reports a legitimate
#: value as a novel class. `permission_denied` and `connection_refused` were
#: covered only by coincidence — they happen to also be `_WALL_TYPES` values.
CLS_UNCLASSIFIED = "unclassified"
CLS_TIMEOUT = "timeout"
CLS_PERMISSION_DENIED = "permission_denied"
CLS_CONNECTION_REFUSED = "connection_refused"

#: The agent's own bugs. It can fix these by writing better code, so repetition
#: is iteration, not a wall — however many times it repeats.
_SELF_INFLICTED = frozenset({
    "NameError", "SyntaxError", "IndentationError", "TabError", "TypeError",
    "AttributeError", "KeyError", "IndexError", "ValueError", "UnboundLocalError",
    "ZeroDivisionError", "PyCompileError", "UnicodeEncodeError",
    "UnicodeDecodeError", "UnicodeError", "AssertionError", "StopIteration",
    "RecursionError", "NotImplementedError",
})

#: Retryable by nature. Two of these is a provider blip, not a blocked task.
_TRANSIENT = frozenset({
    "ConnectionResetError", "ConnectionAbortedError", "BrokenPipeError",
    "TimeoutError", "ReadTimeout", "ReadTimeoutError", "ConnectTimeout",
    "SSLError", "ChunkedEncodingError", "IncompleteRead", "RemoteDisconnected",
})

#: Exception type -> wall class. The identifier is pulled separately below.
_WALL_TYPES = {
    "ModuleNotFoundError": "missing_dependency",
    "ImportError": "missing_dependency",
    "PermissionError": "permission_denied",
    "FileNotFoundError": "missing_file",
    "NotADirectoryError": "missing_file",
    "IsADirectoryError": "missing_file",
    "ConnectionRefusedError": "connection_refused",
    "OperationalError": "db_unavailable",
    "InterfaceError": "db_unavailable",
    "DatabaseError": "db_unavailable",
    "MemoryError": "resource_exhausted",
    "OSError": "resource_exhausted",
}

#: Sentinel reasons handlers emit instead of an exception name. These are the
#: handler's own verdict, so they are the most trustworthy input this has —
#: every one is enumerated from the tree by `test_every_sentinel_reason_is_mapped`,
#: which fails when a new one is added without a decision here.
#:
#: **Ambiguous sentinels are deliberately NOT trip-eligible.** A false wall
#: interrupts a working agent; a missed wall only means the spend ceiling catches
#: it later. The costs are not symmetric, so ambiguity resolves away from the
#: tier that can trip.
_SENTINEL_REASONS = {
    # The agent passed bad or missing arguments — it can fix these itself.
    "scratchpad_empty_code": (TIER_SELF, "empty_code"),
    "scratchpad_missing_code": (TIER_SELF, "missing_argument"),
    "scratchpad_missing_name": (TIER_SELF, "missing_name"),
    # No `action` and no `code`, or an action the tool does not have.
    "scratchpad_unknown_action": (TIER_SELF, "invalid_argument"),
    # `run_command` with no command, or a cwd or timeout of the wrong type.
    "run_command_bad_input": (TIER_SELF, "invalid_argument"),
    "missing_name": (TIER_SELF, "missing_argument"),
    "missing_slug": (TIER_SELF, "missing_argument"),
    "missing_description": (TIER_SELF, "missing_argument"),
    # `edit_artifact` (ENG-4207). A missing task is the agent's own argument.
    "missing_task": (TIER_SELF, "missing_argument"),
    # The editor gave up and put every file back: its patches would not place,
    # or the model stopped answering. The agent can try again or edit another
    # way, so it is its own to recover from, never a wall.
    "edit_not_applied": (TIER_SELF, "edit_not_applied"),
    # The edit landed but failed its browser check twice, so it was put back.
    # Self-inflicted: the code the editor wrote is what failed.
    "edit_check_failed": (TIER_SELF, "edit_check_failed"),
    # The page has no repair cells left this turn (`_out_of_repairs`).
    "out_of_repairs": (TIER_SELF, "invalid_argument"),
    "invalid_type": (TIER_SELF, "invalid_argument"),
    "invalid_port": (TIER_SELF, "invalid_argument"),
    # `update_artifact` refuses `port` where the user cannot reach a backend
    # (cloud turns): the agent's own argument, and the message says why.
    "port_not_allowed": (TIER_SELF, "invalid_argument"),
    "invalid_display": (TIER_SELF, "invalid_argument"),
    # `update_artifact`: a doc renames through its own rename_doc op, and a
    # blank or too long name is the agent's own argument.
    "doc_rename": (TIER_SELF, "invalid_argument"),
    "invalid_name": (TIER_SELF, "invalid_argument"),
    "invalid_health_timeout": (TIER_SELF, "invalid_argument"),
    "invalid_datasources": (TIER_SELF, "invalid_argument"),
    # A refused package spec (flag/URL/path-shaped entry) is the agent's own
    # bad argument, not an environment wall (ENG-1635).
    "package_install_rejected": (TIER_SELF, "invalid_argument"),
    # A pad name that leads outside the venvs folder (absolute, `..`, NUL):
    # the agent's own bad argument, and the message says which part.
    "scratchpad_invalid_name": (TIER_SELF, "invalid_argument"),
    # The single-scratchpad guard's challenge to a NEW pad name. Guidance the
    # agent acts on by reusing the pad it already has (the outcome is even
    # `ok=True`), so it is the agent's own argument choice, never a wall.
    "new_scratchpad_challenged": (TIER_SELF, "invalid_argument"),
    # A cell held for the user's approval and not approved. The user's call,
    # never an environment wall; the model is told to report it, not retry.
    "write_not_approved": (TIER_SELF, "invalid_argument"),
    # A step that changes more than one approval card can list. The agent splits it.
    "write_not_listed": (TIER_SELF, "invalid_argument"),
    # A page-builder step that would have needed the user's approval, refused
    # with no card because the page builder only reads. The builder's own
    # choice of step, never an environment wall; it is told not to retry.
    "write_refused_read_only": (TIER_SELF, "invalid_argument"),
    "artifact_read_only": (TIER_SELF, "invalid_argument"),
    # `read_image`, ENG-2248: both are the agent's own file choice, and both
    # messages tell it what to do instead (use a real image / resize).
    "not_an_image": (TIER_SELF, "invalid_argument"),
    "image_too_large": (TIER_SELF, "invalid_argument"),
    # The agent named something that does not exist. Ambiguous — it could be a
    # genuinely absent resource — but the agent chose the identifier and can
    # list the real ones, so it resolves to the non-tripping side.
    "artifact_not_found": (TIER_SELF, "unknown_resource"),
    "unknown_datasource": (TIER_SELF, "unknown_resource"),
    # Same shape for a path: `read_image` reports the file the agent named as
    # absent. Genuinely absent files exist, but the agent supplied the path and
    # can list the directory, so it resolves to the non-tripping side.
    #
    # NOT named `missing_file`, though that is what it describes (#435 review).
    # `missing_file` is already a CLASS in this module, reached by a different
    # path — `_WALL_TYPES` maps FileNotFoundError to it, `_STATUS_WALLS` maps
    # 404 to it, it is the sole member of `_EXACT_ONLY_CLASSES`, and it gets
    # path-identifier extraction below. A sentinel KEY of the same name that
    # resolves to a DIFFERENT class is the kind of collision a future editor
    # reads straight past.
    "path_not_found": (TIER_SELF, "unknown_resource"),
    # `read_text_file`: each refusal is about the agent's own argument — a
    # path, a range, a file it chose — and the message says what to do instead.
    "missing_path": (TIER_SELF, "missing_argument"),
    "invalid_path": (TIER_SELF, "invalid_argument"),
    "not_a_file": (TIER_SELF, "invalid_argument"),
    "access_denied": (TIER_SELF, "invalid_argument"),
    "file_too_large": (TIER_SELF, "invalid_argument"),
    "not_text": (TIER_SELF, "invalid_argument"),
    "invalid_range": (TIER_SELF, "invalid_argument"),
    "invalid_fields": (TIER_SELF, "invalid_argument"),
    # `create_connector_draft`: a draft outside the allowlist, or a fourth
    # template in one turn. The message says which field or the cap.
    "invalid_draft": (TIER_SELF, "invalid_argument"),
    "draft_limit": (TIER_SELF, "invalid_argument"),
    # `capture_site_style` (ENG-5524). A missing address or an id the
    # conversation never got is the agent's own argument to fix.
    "missing_url": (TIER_SELF, "missing_argument"),
    "unknown_style_reference": (TIER_SELF, "unknown_resource"),
    # The site could not be read (refused, down, not a page, private), or its
    # HTML is an empty shell its scripts fill in. Ambiguous between the site
    # and the agent's choice of address, and the message tells the agent to
    # ask the user instead of retrying, so it stays out of every trip rung.
    "capture_failed": (TIER_UNCLASSIFIED, "unclassified"),
    "site_is_js_shell": (TIER_UNCLASSIFIED, "unclassified"),
    "capture_crashed": (TIER_UNCLASSIFIED, "unclassified"),
    # Genuine walls: the environment is missing something the agent cannot add.
    "package_install_failed": (TIER_WALL, "missing_dependency"),
    "store_unavailable": (TIER_WALL, "service_unavailable"),
    # Could be environment or config and the sentinel does not say which, so it
    # stays out of every trip rung until something distinguishes them.
    "launch_failed": (TIER_UNCLASSIFIED, "unclassified"),
    # Live apps in app slots (`live_app_slots`). The person refused the launch
    # card: their call, like a held cell, never a wall.
    "live_app_not_approved": (TIER_SELF, "invalid_argument"),
    # A `path` or `extra_args` a slot won't run, or launch files the agent
    # made unsendable (a link, a cap, no `backend.py`): its own to fix.
    "live_app_invalid_launch": (TIER_SELF, "invalid_argument"),
    "live_app_invalid_files": (TIER_SELF, "invalid_argument"),
    # No slot answered, no host records launches, or a setting is broken:
    # only the operator can fix these, same shape as `store_unavailable`.
    "live_app_unavailable": (TIER_WALL, "service_unavailable"),
    # Other people hold every slot. Each frees itself in time, so retrying
    # later can succeed: transient, never a wall.
    "live_app_slots_full": (TIER_TRANSIENT, "live_app_slots_full"),
    # Other launches kept the slots busy, or held the launch lock past its
    # limit. They finish in moments, so retrying shortly can succeed.
    "live_app_slots_busy": (TIER_TRANSIENT, "live_app_slots_busy"),
    # The slot image lacks a requirement. A rewritten backend may drop it, or
    # the app may truly need it; nothing here tells which.
    "live_app_missing_package": (TIER_UNCLASSIFIED, "unclassified"),
    # `generate_artifact` stopped somewhere inside its own pipeline. The
    # single string it returns names the node, but the causes behind that
    # node span everything from a truncated spec to a missing data source, so
    # one sentinel cannot pick a tier honestly. Unclassified until the
    # pipeline reports a cause rather than a location.
    "pipeline": (TIER_UNCLASSIFIED, "unclassified"),
    # `read_image`'s catch-all read failure wraps a bare `except Exception`, so
    # one sentinel covers a permissions wall, a corrupt file the agent itself
    # wrote, and a decode bug. Nothing here distinguishes them, so it stays out
    # of every trip rung (ENG-2248).
    "read_failed": (TIER_UNCLASSIFIED, "unclassified"),
    # A bare `except Exception` around a PIL round-trip: a missing Pillow is a
    # wall, a corrupt BMP is not, and the sentinel cannot tell them apart.
    "bmp_convert_failed": (TIER_UNCLASSIFIED, "unclassified"),
    # `read_image` once the model provider refused a request carrying a
    # tool's image and took it without one. The model may take no image
    # input, or the refusal may have had another cause the provider only
    # worded around an image, so it stays out of every trip rung.
    "images_refused": (TIER_UNCLASSIFIED, "unclassified"),
    # `generate_image` (ENG-4024), from `tool_handlers._IMAGE_FAILURE_REASONS`.
    # A safety refusal is about the agent's own prompt, which it may reword.
    "image_refused": (TIER_SELF, "invalid_argument"),
    # The per-turn image cap: the agent's own call count, and the message tells
    # it to stop, so never a wall.
    "image_limit": (TIER_SELF, "invalid_argument"),
    # A rate limit, a provider 5xx, a dropped connection, a reply with no
    # image: retrying later can succeed.
    "image_transient": (TIER_TRANSIENT, "image_transient"),
    # No credits, a model that is not an image model or not on the plan, a
    # refused key, no images API at the endpoint: only the user or the
    # operator can fix these.
    "image_unavailable": (TIER_WALL, "service_unavailable"),
    # Any other refusal, or the file could not be written: nothing says which side.
    "image_failed": (TIER_UNCLASSIFIED, "unclassified"),
    # MCP connectors (ENG-1816): a rejected/expired token needs a user
    # reconnect, same shape as a 401 (`_STATUS_WALLS["401"] = "auth_missing"`)
    # — the agent cannot fix this by retrying, so it's a genuine wall.
    "mcp_permanent_error": (TIER_WALL, "auth_missing"),
    # A custom MCP server whose address is not public: only the user can fix
    # it, by changing the server URL, so retrying never helps.
    "mcp_egress_blocked": (TIER_WALL, "service_unavailable"),
    # A rate limit or transport hiccup — already retried once inside
    # McpSession.call_tool before this reason ever reaches a ToolOutcome, so
    # reaching here means the provider is still down, not a one-off blip.
    "mcp_transient_error": (TIER_TRANSIENT, "mcp_transient"),
    # The same failure on a call that may have changed something. It isn't
    # repeated, and the agent is told to check whether it went through.
    "mcp_outcome_unknown": (TIER_TRANSIENT, "mcp_transient"),
    # The MCP tool itself reported is_error=True. A bare "the tool failed" text
    # covers both a bad argument the agent passed and a genuine provider-side
    # wall, with nothing here to tell them apart — stays out of every trip
    # rung, same reasoning as `read_failed`/`bmp_convert_failed` above.
    "mcp_tool_error": (TIER_UNCLASSIFIED, "unclassified"),
    # A cloud custom MCP tool the member switched off, or a connection the
    # gateway does not know for this turn: only the member can change either.
    "custom_mcp_tool_switched_off": (TIER_WALL, "service_unavailable"),
    "custom_mcp_unknown_connection": (TIER_WALL, "service_unavailable"),
    # Arguments that are not a JSON object or are too large, or an answer too
    # large to show: the agent asks differently.
    "custom_mcp_invalid_request": (TIER_SELF, "invalid_argument"),
    "custom_mcp_too_large": (TIER_SELF, "invalid_argument"),
    # The gateway's answer did not match the call contract: nothing says which side.
    "custom_mcp_invalid_answer": (TIER_UNCLASSIFIED, "unclassified"),
    # The gateway is switched off, or refused this turn's key: no call can
    # work again in this turn, and only the operator or a new turn changes that.
    "custom_mcp_gateway_disabled": (TIER_WALL, "service_unavailable"),
    "custom_mcp_turn_key_refused": (TIER_WALL, "auth_missing"),
    # The browser tool. A malformed step, or an element number from
    # a page that has since changed: the agent re-reads the page and fixes it.
    "browser_bad_input": (TIER_SELF, "invalid_argument"),
    "browser_stale_element": (TIER_SELF, "unknown_resource"),
    # The agent tried to act while the user holds the browser (a hand-over in
    # progress). Waiting is the fix, and the agent caused the clash: self.
    "browser_human_in_control": (TIER_SELF, "invalid_argument"),
    # The agent tried to type into a password, code or card field, which only
    # the user fills. The tool or the browser refused it; handing over is the fix.
    "browser_secret_field": (TIER_SELF, "invalid_argument"),
    # A step held for the user's Approve and not approved: their call, like a
    # held cell, never a wall.
    "browser_step_not_approved": (TIER_SELF, "invalid_argument"),
    # A dialog is open, or the page didn't answer a read in time. Closing the
    # dialog or waiting is the fix.
    "browser_page_blocked": (TIER_TRANSIENT, "browser_page_blocked"),
    # The browser refused the session's credential: the user has to reconnect
    # MindsHub, or the desktop app's browser restarted. The agent cannot fix
    # it by retrying (same as a 401).
    "browser_unauthorized": (TIER_WALL, "auth_missing"),
    # The router doesn't know this turn's key: the host never scoped the turn,
    # so no call in it can work. The next message's turn is scoped afresh.
    "browser_unscoped": (TIER_WALL, "browser_unscoped"),
    # The user's account doesn't have the browser.
    "browser_not_entitled": (TIER_WALL, "browser_not_entitled"),
    # The account used today's browsing allowance; nothing works until it resets.
    "browser_daily_limit": (TIER_WALL, "browser_daily_limit"),
    # A call outside the turn's own browser session or project, or with a
    # credential the browser never takes: the tool sends neither, so code
    # that used the turn's key directly did. Retrying can't fix it.
    "browser_out_of_scope": (TIER_WALL, "browser_out_of_scope"),
    "browser_forbidden": (TIER_WALL, "browser_forbidden"),
    # MindsHub couldn't confirm the account's browser access for a moment.
    "browser_entitlements_unavailable": (TIER_TRANSIENT, "service_unavailable"),
    # Every browser is busy, or this person's browser runs its most tasks at once.
    "browser_at_capacity": (TIER_TRANSIENT, "browser_at_capacity"),
    # The site's edge firewall blocked typed text before it reached the
    # browser; rewording the text is the fix.
    "browser_edge_blocked": (TIER_SELF, "invalid_argument"),
    # A host refused the agent a change only the person may make. The tool
    # never asks for one, so reaching this says nothing about whose fault it is.
    "browser_person_only": (TIER_UNCLASSIFIED, "unclassified"),
    # The browser is starting, waking from idle, or unreachable for a moment.
    "browser_unreachable": (TIER_TRANSIENT, "service_unavailable"),
    # Any other error the browser reported, or an answer the tool couldn't
    # read; its code doesn't say whose fault.
    "browser_error": (TIER_UNCLASSIFIED, "unclassified"),
    # The host has no inspect route (404 not_found). The agent falls back to
    # pixels, so this is neither its mistake nor a wall.
    "browser_inspect_unsupported": (TIER_UNCLASSIFIED, "unclassified"),
    # The computer tool (the user's Mac or PC, through the desktop app's bridge). A
    # malformed action or line: the agent fixes it itself.
    "computer_bad_input": (TIER_SELF, "invalid_argument"),
    # The user stopped the run (Esc twice, or took the mouse or keyboard): their
    # call, never a wall.
    "computer_stopped": (TIER_SELF, "invalid_argument"),
    # The bridge rejected the session's key: the desktop app restarted or the
    # key rotated. Retrying cannot fix it (same as a 401).
    "computer_unauthorized": (TIER_WALL, "auth_missing"),
    # The bridge is starting, restarting or unreachable for a moment.
    "computer_unavailable": (TIER_TRANSIENT, "service_unavailable"),
    "computer_unreachable": (TIER_TRANSIENT, "service_unavailable"),
    # macOS has not given the app Screen Recording or Accessibility permission
    # (on Windows: the app in front runs as administrator), or no screenshot
    # came back. Only the user can change that, but the cause is
    # not certain, so it does not trip.
    "computer_permission_missing": (TIER_UNCLASSIFIED, "unclassified"),
    # The app couldn't be brought to the front before a pointer or key action
    # (another window holds the foreground): the agent tries opening it or asks.
    "computer_not_front": (TIER_UNCLASSIFIED, "unclassified"),
    "computer_no_screen": (TIER_UNCLASSIFIED, "unclassified"),
    # Any other error the bridge reported; its code doesn't say whose fault.
    "computer_error": (TIER_UNCLASSIFIED, "unclassified"),
}

# Identifier extraction, per class. Kept narrow on purpose: a wrong identifier
# splits one wall into several and hides it, which is the failure mode that
# matters here — the opposite error merely groups two walls together, which is
# visible in the data rather than silent.
_MODULE_RE = re.compile(r"No module named ['\"]([\w.]+)['\"]")
# Captures the MODULE, not the symbol. Keying on the symbol split one broken
# package into as many keys as symbols the agent tried to import from it —
# three failures on `pandas` scoring max_exact=1, distinct=3 — and made
# `cannot import name 'read_excel' from 'pandas'` a different wall from
# `No module named 'pandas'`. The `.split(".")[0]` at the use site is a no-op on
# a symbol, which is the evidence the module was always intended.
_IMPORT_NAME_RE = re.compile(
    r"cannot import name ['\"]\w+['\"] from "
    r"(?:partially initialized module )?['\"]([\w.]+)['\"]"
)
_PATH_RE = re.compile(r"['\"]([^'\"]{1,120})['\"]")
_WINERR_PATH_RE = re.compile(r"\[(?:Errno|WinError) \d+\][^:]*: ['\"]?([^'\"]{1,120})")
_HOSTPORT_RE = re.compile(r"([\w.-]+):(\d{2,5})")
_STATUS_RE = re.compile(r"\b(4\d\d|5\d\d)\b")

#: HTTP statuses that are walls rather than blips, mapped to their class.
_STATUS_WALLS = {"401": "auth_missing", "403": "permission_denied", "404": "missing_file"}
#: …and the ones that are always transient, whatever else the text says.
_STATUS_TRANSIENT = frozenset({"429", "500", "502", "503", "504"})

_EXC_LINE_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]*(?:Error|Exception|Warning))\b")

#: Hard cap on what any regex here is allowed to see.
#:
#: `_HOSTPORT_RE` is O(n^2) on input containing no colon — `[\w.-]+` matches
#: greedily from every start position and then fails. Measured: **1,051 ms** on
#: 20,000 characters. Nothing reaches it that long today (the scratchpad handler
#: caps its reason at 160 chars and every other producer emits a short sentinel
#: or an exception name), but that guarantee lives in another file and would be
#: silently lost the first time a handler passes a long reason. Capping here
#: makes it local, and covers every pattern in this module rather than the one
#: that happens to be quadratic.
#:
#: 500 is well past the longest real reason: a traceback's last line arrives
#: pre-truncated to 160.
_MAX_REASON_CHARS = 500


@dataclass(frozen=True)
class RootCause:
    """One failure, classified.

    ``key`` is the exact rung (``class:identifier``); ``cls`` alone is the
    coarse rung that collapses the ENG-836 ping-pong. ``trip_eligible`` is the
    whole safety contract in one boolean — a consumer must never re-derive it
    from the tier, or the exclusion stops being structural.
    """

    tier: str
    cls: str
    identifier: str
    #: False when nothing usable was available and the key came from normalised
    #: result text. Counted separately so the coverage share is measurable
    #: rather than assumed (convention 9's writer-inventory, as a live metric).
    from_reason: bool = True

    @property
    def key(self) -> str:
        return f"{self.cls}:{self.identifier}" if self.identifier else self.cls

    @property
    def trip_eligible(self) -> bool:
        return self.tier in TRIP_ELIGIBLE_TIERS


def _exception_name(reason: str) -> str:
    """The exception type at the head of a reason, or ''.

    `reason` is usually a traceback's LAST line (`tool_handlers.py`), which is
    where the type lives, but a bare `type(exc).__name__` also arrives here from
    the dispatcher's own except-clause.
    """
    reason = (reason or "").strip()
    if not reason:
        return ""
    head = reason.split(":", 1)[0].strip()
    if head and head.replace("_", "").isalnum() and head[0].isupper():
        return head
    m = _EXC_LINE_RE.search(reason)
    return m.group(1) if m else ""


def _identifier_for(cls: str, text: str) -> str:
    """The salient noun for a wall class — the module, path, host or service.

    Normalised through `_normalise_error_signature` when nothing more specific
    is found, so two spellings of the same failure still land together.
    """
    if cls == "missing_dependency":
        m = _MODULE_RE.search(text) or _IMPORT_NAME_RE.search(text)
        if m:
            # Top-level package only: `pandas.io.parsers` and `pandas` are one
            # missing dependency, and the breaker must see them as such.
            return m.group(1).split(".")[0]
    if cls in ("missing_file", "permission_denied"):
        m = _WINERR_PATH_RE.search(text) or _PATH_RE.search(text)
        if m:
            return m.group(1)
    if cls in ("connection_refused", "db_unavailable", "auth_missing"):
        m = _HOSTPORT_RE.search(text)
        if m:
            return f"{m.group(1)}:{m.group(2)}"
    return _normalise_error_signature(text)[:80]


def classify(reason: str, result_text: str = "") -> RootCause:
    """Classify one tool failure.

    `reason` is ENG-1276's `ToolOutcome.reason` — the handler's own machine
    comparable cause. `result_text` is the fallback for handlers that set none;
    keying on it is weaker (it is prose the model can influence) so it is
    recorded as `from_reason=False` and lands in `unclassified`, which is not
    trip-eligible.
    """
    # Bounded before any regex sees it — see `_MAX_REASON_CHARS`.
    reason = (reason or "").strip()[:_MAX_REASON_CHARS]
    if not reason:
        sig = _normalise_error_signature((result_text or "")[:_MAX_REASON_CHARS])
        return RootCause(TIER_UNCLASSIFIED, CLS_UNCLASSIFIED, sig[:80], from_reason=False)

    sentinel = _SENTINEL_REASONS.get(reason)
    if sentinel:
        tier, cls = sentinel
        return RootCause(tier, cls, "")

    exc = _exception_name(reason)

    # The explicit type tables win over the status heuristic, and the ORDER here
    # is the safety property — not a style choice.
    #
    # The status check used to run first, on the reasoning that an HTTPError
    # carrying 429 is transient whatever its class name says. True, but it
    # searched `\b(4\d\d|5\d\d)\b` against the WHOLE reason with no HTTP-shape
    # precondition, so any self-inflicted exception whose message happened to
    # contain a bare 401/403/404 was promoted to `external_wall`, trip-eligible.
    # Measured on real raised exceptions:
    #
    #     {200:..,404:..}[403]        -> KeyError: 403          -> wall, trip=True
    #     assert 404 == 200           -> AssertionError         -> wall, trip=True
    #     SyntaxError … (line 404)    -> wall, trip=True
    #     …the same error at line 405 -> self_inflicted, trip=False
    #
    # That is exactly the "agent retries the same broken line" case this tier
    # exists to exclude, so the guarantee in the module docstring was false for
    # 8 specific integers. `HTTPError` is in neither table, so it still falls
    # through to the status branch — which keeps the legitimate case working.
    if exc in _SELF_INFLICTED:
        return RootCause(TIER_SELF, exc, "")
    if exc in _TRANSIENT:
        return RootCause(TIER_TRANSIENT, exc, "")

    # RESIDUAL, by construction — the guarantee above is scoped to types IN the
    # table, and this branch is what a non-enumerated type falls through to. An
    # agent bug raising a type nobody enumerated (`RuntimeError`, `LookupError`,
    # a bare `Exception`) whose message happens to carry 401/403/404 still mints
    # a trip-eligible `external_wall` — `RuntimeError: record 404 not found` is
    # the realistic shape.
    #
    # Left as-is deliberately: widening `_SELF_INFLICTED` to catch it would have
    # to include `Exception`, which would swallow every genuine wall raised as a
    # generic type. The direction is the safe one — it INFLATES wall counts, so
    # it is visible as noise in the ENG-1492 distribution rather than hiding a
    # wall — and this is measurement-only until ENG-1531 reads any of it.
    #
    # SECOND, OPPOSITE INTERACTION — this branch also runs BEFORE the
    # `_WALL_TYPES` lookup below, so an ENUMERATED wall type whose path or host
    # happens to contain a bare 3-digit 4xx/5xx token is demoted to transient
    # and never reaches `root_cause_wall` or any trip rung. Measured:
    #
    #     FileNotFoundError … '/data/500/report.csv'  -> transient http_500
    #     ConnectionRefusedError … db.internal:503    -> transient http_503
    #     …'/data/report.csv'                         -> external_wall  (control)
    #     …db.internal:5432                           -> external_wall  (control,
    #                                                    4 digits, `\b` blocks it)
    #
    # So the status branch errs BOTH ways: it inflates walls from non-enumerated
    # types (above) and deflates walls from enumerated ones (here). Both are
    # tolerable while nothing consumes the tier, and the motivating dependency
    # walls carry no such tokens (`pyodbc`/`pymssql` are unaffected).
    #
    # For ENG-1531: do not trip on `_STATUS_WALLS` classes without either an
    # HTTP-shape precondition on the reason or a check that the exception type
    # was enumerated — that single precondition fixes both directions at once.
    # And when sizing thresholds from the ENG-1492 distribution, know that walls
    # with numeric ports or paths read LOW. Frequency here is UNMEASURED; the
    # combinatorial floor is 3/900 of uniformly distributed 3-digit tokens.
    status = _STATUS_RE.search(reason)
    if status:
        code = status.group(1)
        if code in _STATUS_TRANSIENT:
            return RootCause(TIER_TRANSIENT, f"http_{code}", "")
        wall_cls = _STATUS_WALLS.get(code)
        if wall_cls:
            return RootCause(TIER_WALL, wall_cls, _identifier_for(wall_cls, reason))

    wall_cls = _WALL_TYPES.get(exc)
    if wall_cls:
        # OSError is the catch-all base class — only treat it as a resource wall
        # when the text actually says so, else it is too coarse to key on.
        if exc == "OSError" and not re.search(
            r"No space|Disk quota|Too many open files|Cannot allocate", reason, re.I
        ):
            return RootCause(TIER_UNCLASSIFIED, CLS_UNCLASSIFIED,
                             _normalise_error_signature(reason)[:80])
        return RootCause(TIER_WALL, wall_cls, _identifier_for(wall_cls, reason))

    # Timeouts and kills the runtime words rather than raises.
    low = reason.lower()
    if "timed out" in low or "timeout" in low or "inactivity" in low or "liveness" in low:
        return RootCause(TIER_TRANSIENT, CLS_TIMEOUT, "")
    if "permission denied" in low:
        return RootCause(TIER_WALL, CLS_PERMISSION_DENIED,
                         _identifier_for(CLS_PERMISSION_DENIED, reason))
    if "connection refused" in low:
        return RootCause(TIER_WALL, CLS_CONNECTION_REFUSED,
                         _identifier_for(CLS_CONNECTION_REFUSED, reason))

    return RootCause(TIER_UNCLASSIFIED, CLS_UNCLASSIFIED,
                     _normalise_error_signature(reason)[:80])


#: Every value `classify` can put in `RootCause.cls`, and every tier. THE
#: authoritative enumeration — a consumer must read these rather than
#: reassembling the tables, which is how `timeout` went missing (ENG-2247).
#:
#: Adding a class means adding it here. That keeps the SET honest; it does not
#: by itself keep a closed-set guard honest, because such a guard only catches
#: an unregistered value if some input actually reaches the branch returning
#: it. Two of ENG-2247's own adversarial inputs missed their branches (an
#: `OSError: ` prefix sent them down `_WALL_TYPES` instead) and the guard
#: still passed. So a new literal needs BOTH an entry here and an input that
#: reaches it.
ALL_CLASSES: frozenset[str] = frozenset(
    set(_SELF_INFLICTED)
    | set(_TRANSIENT)
    | set(_WALL_TYPES.values())
    | {cls for _, cls in _SENTINEL_REASONS.values()}
    | set(_STATUS_WALLS.values())
    | {f"http_{code}" for code in _STATUS_TRANSIENT}
    | {CLS_UNCLASSIFIED, CLS_TIMEOUT, CLS_PERMISSION_DENIED, CLS_CONNECTION_REFUSED}
)

ALL_TIERS: frozenset[str] = frozenset(
    {TIER_SELF, TIER_TRANSIENT, TIER_WALL, TIER_UNCLASSIFIED}
)


@dataclass
class RootCauseLedger:
    """Session-scoped tally of classified failures.

    **Occurrences, never a streak.** A success must not reset anything — that is
    ENG-1276's lesson one level up. The existing per-tool streak reset on
    success, and interleaved false successes (a 404 HTML page that parsed as a
    valid archive) are precisely why it never counted to five through the
    ENG-836 runaway.

    **Lifetime is one ChatSession, and that means different things per host —
    check before reading the numbers as "per conversation".**

    | host | ChatSession built | ledger effectively |
    |------|-------------------|--------------------|
    | CLI (`chat.py`) | once, then loops `turn_stream` | spans the conversation |
    | Cowork (`anton_harness`) | inside `stream_response()`, i.e. per HTTP turn | **per turn** |

    So on the primary product this resets every turn. That was NOT the original
    intent — the design note said session-scoped, on the reasoning that
    ENG-1531 fires once per root cause per session — and it is recorded here
    because the difference is invisible from this file.

    What it still measures correctly: a wall hit repeatedly **within one turn**,
    which is the ENG-836 shape (all four pyodbc/apt/.deb/pymssql attempts were
    in a single turn of 29 calls). What it misses: a wall that persists across
    turns because the user said "try again", where each turn starts from zero.

    Consequence for ENG-1531: its "at most once per root cause per session"
    cannot be built on this object alone — it needs cowork-server to hold the
    ledger per conversation, or to accept per-turn scope deliberately. Sizing
    thresholds from this data is still valid; claiming session coverage is not.
    """

    exact: Counter = field(default_factory=Counter)
    classes: Counter = field(default_factory=Counter)
    tiers: Counter = field(default_factory=Counter)
    failures: int = 0
    with_reason: int = 0
    #: Times the recorder's guard swallowed an exception instead of booking a
    #: failure. Emitted so a BROKEN instrument is distinguishable from a QUIET
    #: one — without it the two are byte-identical:
    #:
    #:     3 wall failures, classifier raising -> failures=0 … wall=0
    #:     3 successes, genuinely clean turn   -> failures=0 … wall=0
    #:
    #: That ambiguity matters because "the wall-repeat population is too small
    #: to justify the control" is one of ENG-1492's own sanctioned conclusions,
    #: so a silent instrument failure reads as a legitimate answer and would
    #: cancel ENG-1531 on the strength of a bug. Same defect `reason_coverage`
    #: was built to fix, one level down: a metric must not exclude its own
    #: failures from its own denominator.
    #:
    #: Deliberately NOT counted in `failures` — that would corrupt the very
    #: distribution this exists to protect. It is a separate signal.
    classify_errors: int = 0

    def note_error(self) -> None:
        """Record that the guard caught something. Must never raise."""
        self.classify_errors += 1

    def add(self, rc: RootCause) -> None:
        self.failures += 1
        self.tiers[rc.tier] += 1
        if rc.from_reason:
            self.with_reason += 1
        if not rc.trip_eligible:
            # Counted in `tiers` for the coverage picture, but kept out of the
            # rungs a trip could ever read. This is where "structurally cannot
            # trip" actually happens.
            return
        self.exact[rc.key] += 1
        if rc.cls not in _EXACT_ONLY_CLASSES:
            self.classes[rc.cls] += 1

    @property
    def max_exact(self) -> int:
        return max(self.exact.values(), default=0)

    @property
    def max_class(self) -> int:
        return max(self.classes.values(), default=0)

    @property
    def top_class(self) -> str:
        return self.classes.most_common(1)[0][0] if self.classes else ""

    @property
    def reason_coverage(self) -> float:
        """Share of failures that carried a usable `ToolOutcome.reason`.

        The live form of the writer inventory: a key computed over a third of
        failures would set thresholds wrong in the safe-looking direction, and
        this is the number that says whether that is happening.

        **Read this together with `classify_errors`.** A classification that
        RAISED reaches neither counter, so it leaves this ratio entirely — on
        partial failure the number reads high:

            3 classified (2 with reason) + 2 raised
              -> reported 0.667, true 2/5 = 0.4

        The systematic case is safe rather than flattering (if every
        classification raises, `failures` is 0 and this reads 0.0, not 1.0), and
        `classify_errors` is non-zero in both cases — so a dashboard should
        treat any `classify_errors > 0` as "this ratio is an over-estimate"
        rather than trusting it at face value.
        """
        return (self.with_reason / self.failures) if self.failures else 0.0

    def event_fields(self) -> dict:
        """Flat properties for the turn's analytics event and log line.

        **Emitted per turn; the VALUES are cumulative for the ledger's lifetime**
        (see the class docstring — one turn under Cowork, the whole conversation
        under the CLI). The names read as per-turn and are not.

        This matters for ENG-1492's actual deliverable, the distribution that
        sets ENG-1286/ENG-1531's thresholds: on a host where the ledger spans
        turns, a 10-turn session emits 10 events whose counts only climb, so a
        naive per-EVENT percentile is dominated by long sessions and reads high.
        Take the LAST event per session, or compute per-session maxima — never
        a percentile over the raw event stream.
        """
        return {
            "root_cause_failures": self.failures,
            "root_cause_classify_errors": self.classify_errors,
            "root_cause_distinct": len(self.exact),
            "root_cause_max_exact": self.max_exact,
            "root_cause_max_class": self.max_class,
            "root_cause_top_class": self.top_class,
            "root_cause_reason_coverage": round(self.reason_coverage, 3),
            "root_cause_self_inflicted": self.tiers.get(TIER_SELF, 0),
            "root_cause_transient": self.tiers.get(TIER_TRANSIENT, 0),
            "root_cause_wall": self.tiers.get(TIER_WALL, 0),
            "root_cause_unclassified": self.tiers.get(TIER_UNCLASSIFIED, 0),
        }
