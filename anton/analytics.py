"""Fire-and-forget analytics events.

Every call spawns a daemon thread that issues a single GET request to the
configured analytics URL.  The request carries the action name, a timestamp,
an anonymous machine fingerprint, and whatever the caller passes as
``extra`` query parameters.  No conversation content, ever.

Where these events actually land
================================

Two sinks, chosen per event name — see ``_POSTHOG_EVENTS``.

**Direct to PostHog, project 424726 ("MindsHub main").**  Events named in
``_POSTHOG_EVENTS`` POST straight to the Capture API.  Every property
survives, because nothing sits in between to drop them.

**Everything else goes to the collector lambda,** which relays into PostHog
project 355390 ("Anton") — verified 2026-08-06, where those events appear
tagged ``source = mindsdb-zoominfo-lambda``.  That path filters **twice**:
it relays only actions beginning ``anton_`` or ``ds_connect`` (a prefix
rule, case-sensitive), and of the properties only ``action``, ``aid``,
``engine``, ``llm_provider`` and ``has_mdb_key`` survive.  It returns
**HTTP 200 while dropping**, and ``_fire`` never reads the response, so a
caller cannot tell (ENG-1355).

This docstring asserted the opposite until ENG-1495 — it claimed every
``extra`` kwarg became a queryable property, "not an allowlist".  That was
false, and it is the likeliest reason ``turn_completed`` shipped with a sink
that produced nothing at all: it told the author no collector work was
needed.  Do not restore that claim for either path.

Consequences worth knowing before adding a caller:

* **Choose the sink deliberately.**  A new event left on the collector path
  arrives with its properties stripped unless they are the five above, and
  does not arrive at all unless its name carries one of the two prefixes.
* **``distinct_id`` is the ``aid`` fingerprint on both paths, so these events
  are per-INSTALL, not per-user** — with one exception.  A PostHog-routed
  event that carries a non-empty ``user_id`` (today only ``turn_completed``,
  when the host supplied the account; ENG-2121) is keyed on that instead: the
  Keycloak ``sub`` that the console, the desktop renderer's PostHog client and
  the billing mirror all key on, so the turn joins the person who signed up
  and paid.  Every other event, and a turn whose host did not say who the user
  is, stays per-install and needs the ``conversation_id`` -> Langfuse -> user
  hop for per-user questions.
* PostHog additionally enriches server-side with IP and GeoIP.

Identifier policy
=================

Events were originally fingerprint-only.  ``turn_completed`` (the per-turn
cost event) also sends an opaque **join key** — ``conversation_id``, the same
value emitted as ``Langfuse-Session-Id`` — so a turn's cost can be tied to
its trace when investigating a runaway.  The id carries no personal data on
its own; resolving it to a person requires Langfuse access, and Langfuse
already holds the full conversation content for the same session, so this
adds no disclosure that path doesn't already have.

``turn_completed`` also carries the **account key** when the host knows it
(ENG-2121): ``user_id`` (the Keycloak ``sub``) and ``organization_id``, both
opaque UUIDs, validated as such before they get here.  They add no disclosure
PostHog lacks: the same ``sub`` is already the ``distinct_id`` of every
identified event in project 424726.

Still never sent, by any caller: message text, prompts, tool output, file
paths, credentials, hostnames, or email addresses.

Guarantees:
  • Never blocks the caller.
  • Never raises — all exceptions are silently swallowed.
  • Exit waits briefly for sends already in flight (see ``flush``), then
    gives up.  Daemon threads are killed at interpreter shutdown, so
    without that wait a send started just before exit is simply lost.

Machine fingerprint
===================

Each event includes an ``aid`` (Anton Installation ID) — a deterministic
SHA-256 hash of the machine's MAC address (``uuid.getnode()``).  This is:

  • **Anonymous**: the hash is one-way; the raw MAC never leaves the
    device.  No hostname, no platform, no PII.
  • **Stateless**: no file on normal machines — computed from the MAC.
  • **Stable**: changes only if the primary network adapter changes.

Fallback for Docker / containers: if Python can't find a real MAC
(detected via the multicast bit), a random UUID is persisted to
``~/.anton/.installation_id`` so it stays stable across restarts.
File I/O only happens in this edge case — normal desktops never
touch disk.

The ``aid`` is truncated to 16 hex characters (~64 bits of entropy) —
enough to be collision-free across millions of installations, short
enough to be a readable query parameter.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from anton.config.settings import AntonSettings

logger = logging.getLogger(__name__)

_TIMEOUT = 3  # seconds

# ── Exit flush (ENG-1617) ───────────────────────────────────────────
# Every send runs in a daemon thread, and daemon threads are killed at
# interpreter shutdown without running to completion.  In a long-lived
# process that is harmless — the thread finished minutes ago.  In a
# short-lived one it means the event is silently lost.
#
# ``anton/cloud_turn/__main__.py`` runs exactly one turn and returns, so
# ``turn_completed``'s POST races teardown.  Measured 2026-08-14 on
# CPython 3.14, a daemon thread started immediately before ``main()``
# returns does not finish *at any duration* — not at 200ms, not at 1ms:
#
#     daemon needing   1ms  ->  did NOT finish
#     daemon needing   5ms  ->  did NOT finish
#     daemon needing  50ms  ->  did NOT finish
#     daemon needing 200ms  ->  did NOT finish
#
# So this is not a race the cloud path sometimes loses.  On that entry
# point it loses every time.
#
# The wait lives here rather than in each host on purpose: a new
# short-lived entry point would otherwise reintroduce the bug by
# forgetting, which is how this one arrived.
#
# Why 1 second.  Measured round trip of a real POST to
# ``us.i.posthog.com/capture/`` on 2026-08-14, 12 samples:
#
#     cold (DNS + TLS handshake)  351 ms
#     median                      283 ms
#     max                         296 ms
#
# urllib opens a fresh connection per ``urlopen``, so a one-shot process
# pays the cold number every time.  1s is ~3x the median with headroom for
# a slower network, and stays well under ``_TIMEOUT``'s 3s — a send that
# has genuinely hung costs exit 1s rather than 3s.  It is a ceiling, not a
# cost: ``flush`` returns immediately when nothing is outstanding, which is
# the normal case for an interactive CLI, where the event went out long
# before the user quit.
_FLUSH_TIMEOUT = 1.0  # seconds, total across all outstanding sends

# One entry per send still in flight.  Events rather than Thread objects
# because ``Event.wait`` gives the same semantics as ``Thread.join`` without
# holding a reference to the thread — which keeps this working when a caller
# or a test substitutes something else for ``threading.Thread``.
_pending: set[threading.Event] = set()
_pending_lock = threading.Lock()

# ── The PostHog sink (ENG-1495) ─────────────────────────────────────
# The register of events that bypass the collector and post straight to
# PostHog, each with its own properties documented — the same shape as
# cowork's renderer register (``src/renderer/cowork/lib/analytics.js``), so
# both clients read the same way.
#
#   turn_completed   ended_by, verification_skipped ("true" when the turn
#                    completed without a verifier verdict — denied, latched,
#                    or skipped for a page out of repair cells,
#                    ENG-1632 — so honest-stop denominators can exclude it),
#                    tokens_total, input_tokens, output_tokens,
#                    cache_read_tokens, cache_creation_tokens, llm_calls,
#                    rounds, continuations, peak_context_tokens, duration_ms,
#                    {planning,coding,router}_{model,tokens,calls},
#                    unknown_{tokens,calls}, llm_provider, endpoint_class,
#                    error_type, grace_granted + grace_tokens ("" or "ceiling":
#                    the one-time spend-ceiling extension granted this turn,
#                    and its size), limit_continues (times the user
#                    answered "Keep going" at the spend ceiling or round
#                    cap), limit_message_continues (times the turn's own
#                    message carried it past one of those limits without
#                    asking), verifier_failure + verifier_error_type
#                    (WHY the completion verifier produced no verdict — the
#                    loop's truncated/transient/hard/denied class, or
#                    latched_{hard,truncated,denied,mixed} for a turn that made
#                    no call because an earlier one latched, out_of_repairs
#                    for a turn that skipped it for a page out of repair
#                    cells, plus the
#                    content-free exception type; "" on verified turns; ENG-1858),
#                    harness, surface (desktop / web / cli — WHERE
#                    the user was, "" when the host did not say; ENG-1945),
#                    user_id + organization_id (WHO: Keycloak sub and active
#                    org, opaque UUIDs, "" when the host did not say; a
#                    non-empty user_id is also the distinct_id; ENG-2121),
#                    anton_version, conversation_id, turn_index,
#                    turn_attempt_id (unique per turn EXECUTION — `turn_index`
#                    is only a position in the history and REPEATS across a
#                    retried or cancelled attempt, so the pair
#                    (conversation_id, turn_index) is NOT a unique key;
#                    ENG-2243). Count attempts with turn_attempt_id, turns with
#                    (conversation_id, turn_index). Absent on pre-ENG-2243
#                    builds — read as unknown, never as a value.
#
#   rule_retrieval   outcome, when_rules, kept_rules, rules_chars,
#                    stop_reason, input_tokens, output_tokens, duration_ms
#                    (anton/core/memory/cortex.py::_emit_rule_retrieval)
#
#   tool_completed   name, ok ("true"/"false"/"unknown" — the dispatch loop's
#                    definitive verdict, never a prose guess; "unknown" is an
#                    unmigrated handler or a cancelled exec), duration_ms
#                    (human wait already subtracted), error_type (exception
#                    CLASS name when the failure was a raise, "" otherwise —
#                    never the message, which carries paths and user input).
#                    One event per executed tool call; tool arguments and
#                    result content are deliberately absent (ENG-1486).
#                    surface mirrors turn_completed's (ENG-1945).
#                    root_cause_tier + root_cause_class (WHY it failed, in
#                    `anton/core/root_cause.py`'s vocabulary — `self_inflicted`
#                    / `transient` / `external_wall` / `unclassified`, and the
#                    class within it, which is USUALLY the exception name but
#                    is a sentinel class where the handler declared the failure
#                    itself: `empty_code`, `missing_argument`,
#                    `invalid_argument`, `unknown_resource`, `missing_name`.
#                    Do NOT join this against Python exception names — nine
#                    `_SENTINEL_REASONS` map to `self_inflicted` with non-
#                    exception classes, and `scratchpad_empty_code` is one of
#                    scratchpad's own, so that join silently drops every
#                    argument-validation failure. `timeout` is likewise a
#                    literal, not a type name. `error_type` above only fills in on a
#                    RAISE; the dominant tool returns a verdict instead, so 83%
#                    of failures had no cause before ENG-2247. Both are "" on
#                    success and on an unmigrated handler (`ok="unknown"`).
#                    Read them as a PAIR with `ok` — a cause only exists where
#                    the handler said `ok=false`. Same vocabulary as
#                    turn_completed's `root_cause_*` tally, so where both
#                    populate they agree; unlike that tally, these are per CALL
#                    and carry no cumulative-ledger caveat.
#                    They do NOT reconcile row-for-row, and the gap is
#                    systematic rather than rare. An `ok="unknown"` call (any
#                    handler returning a plain string — most of them, see
#                    ENG-2248) is COUNTED by the turn tally as `unclassified`
#                    and left BLANK here, because inventing a verdict from
#                    prose the model can influence is the ENG-1276 defect one
#                    level up. So `sum(tool rows by tier)` runs systematically
#                    short of `turn_completed.root_cause_failures`; that is the
#                    design, not drift. (The inverse also exists but is
#                    unreachable today: a multimodal `ok=false` result would
#                    populate here and not in the tally — see
#                    `_tool_failure_cause`.)
#                    conversation_id + turn_index mirror turn_completed's
#                    values, so a tool row joins to its parent turn row and,
#                    via Langfuse sessionId, to the gateway trace.
#                    turn_attempt_id also mirrors it, and is the key the join
#                    should actually use: turn_index alone matched every retry
#                    of the same turn (18.5% of these rows joined to more than
#                    one turn row before ENG-2243).
#                    Not "empty when no books are open" — both emit sites are
#                    inside the tool loop, so that state is unreachable. The
#                    divergence that IS reachable: with books closed,
#                    turn_index falls back to _turn_count + 1 while this would
#                    be "", so the two join keys would disagree about whether a
#                    parent turn row exists. Prefer this key and treat an empty
#                    value as a pre-ENG-2243 build, never as "no parent".
#                    (anton/core/session.py::_emit_tool_completed)
#
#   browser_jev_step jev_action, p_action, ms: one step Jev took in `run`
#                    when browser_jev is "on". Not `action`: send_event's own
#                    parameter has that name
#                    (anton/core/browser/tool.py::_do_run)
#
#   browser_human_check kind ("Cloudflare", "reCAPTCHA", "hCaptcha" or "a
#                    security check"): the tool handed a human check to the
#                    user (anton/core/browser/tool.py::_unless_human_check)
#
#   browser_hand_over_waits state ("checked" or "filled"): the model handed
#                    the browser to the user with wait_for naming one element,
#                    a checkbox or toggle to be checked or a field to be
#                    filled (anton/core/browser/tool.py::_do_hand_to_user)
#
# Every event listed here also carries `environment`: the deployment that sent
# it, from ANTON_DEPLOYMENT_ENV (`prod`, `staging`, `dev`, ...). It is "" wherever
# no host set it, such as the CLI, so "" means unknown, not production. Absent
# on builds that predate it.
#
# An event NOT listed here keeps the collector path, so moving one is an
# explicit decision rather than something that happens by default.
_POSTHOG_EVENTS = frozenset(
    {
        "turn_completed",
        "rule_retrieval",
        "scratchpad_package_installed",
        "tool_completed",
        "browser_jev_step",
        "browser_human_check",
        "browser_hand_over_waits",
    }
)

# `$lib` names the sender, matching the convention the other emitters follow
# (`cowork-desktop`, `mindshub-site-beacon`), so a per-emitter breakdown in
# project 424726 stays honest.
_LIB = "anton-library"

# urllib's default ``Python-urllib/3.x`` is answered with 403 by some edges.
# Only ``_fire_posthog`` sends this; ``_fire`` still sends urllib's default.
_POSTHOG_USER_AGENT = "anton-posthog/1.0"

# Transport noise, not analytics: appended as a cache buster for the GET path.
# Carries no meaning as a property, so the PostHog payload drops it.
_CACHE_BUSTER_KEY = "_"

# Cached after first computation — the fingerprint never changes within
# a process, so computing it once is sufficient.
_cached_aid: str | None = None

# Cached CI detection. Env-derived (no PII), consistent with this module's
# anonymous design. CI/automation traffic is dropped entirely (see send_event)
# rather than tagged, so it can't pollute the product funnel. Driven by an
# explicit Anton-owned signal (ANTON_IS_CI) with known provider markers as a
# convenience fallback; the bare ``CI`` var is intentionally not consulted —
# it's frequently set to "false" or leaks into local dev shells (ENG-385).
_cached_is_ci: bool | None = None


def _env_true(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _is_ci() -> bool:
    """Return True for Anton automation/CI traffic (cached, env-only)."""
    global _cached_is_ci
    if _cached_is_ci is None:
        _cached_is_ci = (
            _env_true("ANTON_IS_CI")
            or _env_true("GITHUB_ACTIONS")
            or _env_true("GITLAB_CI")
            or _env_true("BUILDKITE")
            or _env_true("CIRCLECI")
            or _env_true("TF_BUILD")
            or bool(os.environ.get("JENKINS_URL"))
        )
    return _cached_is_ci


def get_installation_id() -> str:
    """Return a deterministic, anonymous machine fingerprint.

    The fingerprint is a truncated SHA-256 of the MAC address on normal
    machines. If no real MAC is available (Docker containers with stripped
    networking), a random UUID is persisted to ``~/.anton/.installation_id``
    as a one-time fallback. Computed once per process and cached.

    **The format is depended on outside this repo.** cowork-server serves this
    value on ``/health`` and cowork's renderer validates it as **lowercase
    hex** before stamping it as the join key that connects anton's per-turn
    cost events to an identified user (ENG-1689). Those consumers deliberately
    do *not* pin the width, so widening the ``[:16]`` truncation is safe —
    moving off lowercase hex is not, and would silently drop the key rather
    than fail loudly.

    Two limits worth knowing before changing either, since both are the change
    someone would plausibly make:

    - **The width freedom stops at 64.** The consumer bound is ``{8,64}``, so
      anything up to a full SHA-256 hexdigest is fine, including dropping the
      truncation entirely. A longer digest left untruncated is not — SHA-512 is
      128 hex characters and would be rejected.
    - **A replacement sentinel must stay NON-HEX.** cowork-server filters
      ``"unknown"`` by name, but cowork's renderer rejects it only because it
      fails the hex test — and the renderer is the side that mints the join
      key. So a hex-shaped sentinel (``"0000000000000000"`` being the obvious
      accident) would pass validation and stamp every unfingerprintable machine
      with the *same* key, merging them into one identity. That is the exact
      over-merge this value is guarded against, arriving through the door the
      guard is assumed to cover.

    The ``"unknown"`` return below exists for that reason: every
    unfingerprintable machine reports the same string, so it must never be
    usable as a join key.

    Returns:
        A 16-character hex string, or ``"unknown"`` when the machine cannot be
        fingerprinted at all.

        64 bits on the real-MAC path (a sha256 prefix). The no-MAC fallback
        persists ``uuid4().hex[:16]``, which is 60: hex position 12 is uuid4's
        version nibble, so it is the literal ``4`` in every id that branch ever
        writes. Left as-is deliberately — changing the derivation would give
        every already-fingerprinted Docker install a NEW ``aid`` and break the
        continuity of that identity — but do not repeat the 64-bit claim for
        it. Noted while correcting the same error in
        ``TurnCost.attempt_id`` (#431 review).
    """
    global _cached_aid
    if _cached_aid is not None:
        return _cached_aid

    try:
        node = uuid.getnode()
        is_random_fallback = bool(node & (1 << 40))  # multicast bit = Python faked it

        if is_random_fallback:
            # No real MAC (e.g. Docker with stripped networking).
            # Persist a UUID to disk so it's stable across restarts.
            from pathlib import Path

            from anton.utils.private_dir import (
                PrivateFolderRefused,
                anton_dir_refused,
                host_anton_home,
                left_unread,
                write_text_with_umask_mode,
            )

            path = Path("~/.anton/.installation_id").expanduser()
            if anton_dir_refused(path.parent) or left_unread(path):
                # The start refused ~/.anton, or passed over root's id there,
                # such as one its group or others can write: an id there may
                # be another account's, and nothing is written there. This
                # run keeps its own.
                _cached_aid = uuid.uuid4().hex[:16]
            elif path.is_file():
                _cached_aid = path.read_text(encoding="utf-8").strip()[:16]
            else:
                _cached_aid = uuid.uuid4().hex[:16]
                # The id is a random tag, not a secret, so a ~/.anton that
                # can't be made private for any other reason, such as a
                # read-only filesystem, must not stop it being saved, as the
                # updater's skip marker is. A refused one keeps it for the run.
                # It goes to a temp file whose name is new for each write, so
                # a link at the id's name is replaced, not followed.
                try:
                    host_anton_home()
                    saves = True
                except PrivateFolderRefused:
                    saves = False
                except OSError:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    saves = True
                if saves:
                    write_text_with_umask_mode(path, _cached_aid + "\n")
        else:
            _cached_aid = hashlib.sha256(str(node).encode()).hexdigest()[:16]
    except Exception:
        _cached_aid = "unknown"
    return _cached_aid


def _deployment_env(value: object) -> str:
    """The operator's environment label, or "" when unset or not a short slug.

    Bounded so an environment variable cannot carry free text into an event.
    """
    label = str(value or "").strip().lower()
    if 0 < len(label) <= 32 and label[0].isalnum() and all(
        ch.isascii() and (ch.isalnum() or ch in "-_") for ch in label
    ):
        return label
    return ""


def _account_id(value: str | None) -> str | None:
    """A UUID-shaped account id in canonical form, or None for anything else."""
    if not value:
        return None
    try:
        return str(uuid.UUID(str(value).strip()))
    except ValueError:
        return None


def _posthog_body(key: str, action: str, params: dict[str, str]) -> bytes:
    """Build the PostHog Capture API payload for one event.

    ``aid`` becomes ``distinct_id`` and is kept as a property too, so a query
    can group on the install without touching person data.  A non-empty
    ``user_id`` wins over it (ENG-2121): that is the Keycloak ``sub`` every
    identified emitter in this project keys on, so the event lands on the
    existing Person.  ``$process_person_profile`` stays False either way, and
    PostHog attaches a personless event to a Person that already exists for
    its distinct_id without creating or updating one, so this joins identities
    without minting any.  ``timestamp`` is
    promoted to PostHog's own field: it is the moment the turn ended, not the
    moment a queued daemon thread got around to sending, and for a cost event
    that difference is the one you would go on to plot.

    Deliberately no ``$insert_id`` — but not for the reason this comment
    used to give (#431 review). It said the natural key
    ``(conversation_id, turn_index)`` was unusable because an abandoned turn's
    books and a later retry can legitimately share both. True, and ENG-2243
    then created the key that does not: ``turn_attempt_id`` is unique per turn
    EXECUTION, so ``(conversation_id, turn_attempt_id)`` would be a sound
    dedupe key.

    The standing reason is the second half: ``TurnCost.emitted`` already stops
    the same books emitting twice, one layer earlier and for every sink at
    once. So dedupe here would be redundant on the path that matters and could
    only add a way to lose real events. Kept out on those grounds, not on the
    absence of a key.
    """
    properties = {
        k: v for k, v in params.items()
        if k not in (_CACHE_BUSTER_KEY, "action", "timestamp")
    }
    # Checked here as well as at the emit site, so no future caller can turn
    # free text (an email address, say) into a distinct_id or a property.
    user_id = _account_id(params.get("user_id"))
    for name in ("user_id", "organization_id"):
        if name in properties and _account_id(properties[name]) is None:
            del properties[name]
    properties["$lib"] = _LIB
    # Store the event without creating a Person for the install fingerprint.
    # Without this every `aid` becomes a "person" in project 424726, which is
    # keyed on the Keycloak `sub` — so machine fingerprints would be counted
    # alongside real identified users in every person metric and cohort there,
    # and no later query can separate them again.
    properties["$process_person_profile"] = False

    return json.dumps(
        {
            "api_key": key,
            "event": action,
            "distinct_id": user_id or params.get("aid") or "unknown",
            "timestamp": params.get("timestamp"),
            "properties": properties,
        }
    ).encode()


def _fire_posthog(url: str, body: bytes) -> None:
    """POST one Capture payload.  Runs inside a daemon thread.

    Reads the status and logs a non-2xx at debug.  Still fire-and-forget — no
    retry, no raise, no effect on the caller — but the failure leaves a trace on
    the machine where it happened instead of only in an aggregate nobody has
    built yet.

    **What this does and does not catch.**  Measured against the live endpoint,
    2026-08-13:

        bogus api_key      -> HTTP 200  {"status":"Ok"}     <- NOT detectable
        real api_key       -> HTTP 200  {"status":"Ok"}
        malformed payload  -> HTTP 400  "failed to hydrate events..."
        absent  api_key    -> HTTP 401  "event submitted without an api_key"

    So this catches a malformed payload and any transport failure, and it
    **cannot** catch a wrong, rotated or revoked project token: PostHog accepts
    an invalid key with 200 and drops the event server-side.  The 401 is
    unreachable from here — ``send_event`` returns early when the key is empty,
    so a request without one is never built.  A token problem is therefore
    invisible from this side by construction, which is exactly why the
    zero-volume alert on ``turn_completed`` is not optional.

    Note the rejection is caught as ``HTTPError``, not read off a response.
    ``urlopen`` **raises** on 4xx/5xx rather than returning something with a
    ``.status`` to inspect — an earlier version of this function checked the
    status inside a ``with`` block that a rejection never reaches, and its test
    passed only because the stub returned where urllib raises.
    """
    try:
        # Inside the try on purpose: `Request()` raises ValueError on a malformed
        # URL, and a bad `ANTON_POSTHOG_HOST` is a user-supplied value. This runs
        # in a daemon thread, outside `send_event`'s guard, so anything escaping
        # here reaches the user as a traceback mid-session — which would break
        # this module's stated guarantee that it never raises.
        request = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "User-Agent": _POSTHOG_USER_AGENT,
            },
        )
        urllib.request.urlopen(request, timeout=_TIMEOUT)
    except urllib.error.HTTPError as exc:
        # The status is worth more than a traceback to whoever is reading logs
        # on a user's machine.
        logger.debug("posthog capture rejected: HTTP %s", exc.code)
    except Exception:
        logger.debug("posthog capture failed", exc_info=True)


def _spawn(target, *args) -> None:
    """Start one sender thread and register it as outstanding.

    The registration is added *before* the thread starts and cleared in a
    ``finally``, so a send is either visible to ``flush`` or already finished —
    never in a gap between the two.
    """
    done = threading.Event()
    with _pending_lock:
        _pending.add(done)

    def run() -> None:
        try:
            target(*args)
        finally:
            done.set()
            with _pending_lock:
                _pending.discard(done)

    try:
        threading.Thread(target=run, daemon=True).start()
    except Exception:
        # A thread that never started will never clear its own registration,
        # and a stale one costs every later `flush` the full budget waiting for
        # a send that is not happening. Clear it here and re-raise into
        # `send_event`'s guard, which is where "never raises" is enforced.
        with _pending_lock:
            _pending.discard(done)
        raise


def flush(timeout: float = _FLUSH_TIMEOUT) -> None:
    """Wait up to ``timeout`` seconds, in total, for in-flight sends to land.

    Registered with ``atexit`` below, so short-lived processes get this without
    asking.  Callers may also invoke it directly.

    ``timeout`` is a whole budget shared across every outstanding send, not a
    per-send allowance — otherwise a turn that emitted several events could
    hold exit for a multiple of it.

    Best-effort by design.  When the budget runs out the remaining sends are
    abandoned and the process exits; this narrows the loss window, it does not
    close it.  Never raises, in keeping with the rest of the module.
    """
    try:
        deadline = time.monotonic() + timeout
        with _pending_lock:
            outstanding = list(_pending)
        for done in outstanding:
            remaining = deadline - time.monotonic()
            # Both halves of the budget check matter. `remaining <= 0` catches a
            # budget already spent by earlier sends; `not done.wait(...)` catches
            # it running out *inside* the wait, which is what happens whenever
            # there is a single outstanding send — the common case. Checking only
            # the first left exactly that case exiting the loop silently, so the
            # loss it exists to record was the one it never recorded.
            if remaining <= 0 or not done.wait(remaining):
                logger.debug("analytics flush budget exhausted, %d send(s) abandoned",
                             sum(1 for d in outstanding if not d.is_set()))
                return
    except Exception:
        logger.debug("analytics flush failed", exc_info=True)


# Runs during interpreter shutdown, while daemon threads are still alive and
# schedulable — CPython calls atexit callbacks before tearing down the thread
# state that kills them. Registering at import is what makes this the module's
# responsibility rather than each host's.
atexit.register(flush)


def send_event(settings: "AntonSettings", action: str, **extra: str) -> None:
    """Send an analytics event in a background thread.

    Args:
        settings: Resolved AntonSettings (checked for analytics_enabled / analytics_url).
        action: Event name, e.g. ``"anton_started"``.
        **extra: Additional key=value pairs appended as query parameters.

    CI/automation traffic (ANTON_IS_CI, or a known CI provider) is dropped
    rather than sent, so it can't pollute the product funnel (no PII either way).

    Nothing is sent while a ``.env`` of the settings went unread this run,
    as when the start refused ``~/.anton``, or once the start's check
    refused a ``.env`` it covers, such as ``~/.anton/.env`` or
    ``~/.cowork/.env``, or a later check of one, for a settings read, the
    workspace's read or a save, left it out because it refused it or
    couldn't finish (`anton.config.settings.settings_may_be_unread`): an
    opt-out saved there would go unseen, and ``settings`` may come from
    that read. Every sender goes through here, including the ones that
    build a fresh ``AntonSettings()``.
    """
    try:
        if not settings.analytics_enabled:
            return
        from anton.config.settings import settings_may_be_unread

        if settings_may_be_unread():
            return
        # Drop CI/automation traffic entirely — no value in product analytics
        # from CI runs, and dropping avoids a per-query exclusion filter.
        if _is_ci():
            return

        params: dict[str, str] = {
            "action": action,
            "aid": get_installation_id(),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            _CACHE_BUSTER_KEY: str(int(time.time() * 1000)),
        }
        params.update(extra)

        # Blanking ``analytics_url`` has always stopped EVERY event, because the
        # ``if not url: return`` below used to sit above this branch. Keep that
        # true: it is a de-facto kill switch people rely on, and a routed event
        # that ignored it would start shipping turn metadata to PostHog on
        # upgrade for someone who had deliberately switched telemetry off, with
        # nothing telling them.
        #
        # Re-pointing the URL at a private collector is NOT treated as
        # suppression here — that is a live question about what the variable
        # means, not something to settle silently. ``ANTON_POSTHOG_KEY=""``
        # disables this sink specifically; both are documented in
        # docs/configure/analytics.md.
        if not settings.analytics_url:
            return

        if action in _POSTHOG_EVENTS:
            # POST, not GET: a query string is copied into gateway, CDN and WAF
            # access logs, which is how the sibling endpoint ended up with real
            # email addresses in them (ENG-1355 §2). A body is not.
            key = getattr(settings, "posthog_key", "") or ""
            host = (getattr(settings, "posthog_host", "") or "").rstrip("/")
            if not key or not host:
                return
            # Always present, "" included, so a query can tell a build that
            # carries the field from one that predates it.
            params["environment"] = _deployment_env(
                getattr(settings, "deployment_env", ""))
            _spawn(_fire_posthog,
                   f"{host}/capture/", _posthog_body(key, action, params))
        else:
            url = settings.analytics_url
            _spawn(_fire, f"{url}?{urllib.parse.urlencode(params)}")
    except Exception:
        pass


def _fire(url: str) -> None:
    """Perform the actual HTTP GET.  Runs inside a daemon thread."""
    try:
        urllib.request.urlopen(url, timeout=_TIMEOUT)
    except Exception:
        pass
