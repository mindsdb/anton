"""Extra tools for the open source terminal agent."""

from __future__ import annotations

import dataclasses
import os
import re
import uuid
from typing import TYPE_CHECKING

from anton.core.tools.tool_defs import ToolDef
from anton.utils.datasources import _SCRUB_MARKER


if TYPE_CHECKING:
    from rich.console import Console

    from anton.core.datasources.datasource_registry import DatasourceEngine, DatasourceField
    from anton.core.session import ChatSession
    from anton.publisher import ArtifactShareOrgRequiredError


SECRET_NAME_TOKENS = (
    "password", "secret", "token", "api_key", "key",
    "auth", "credential", "private",
)
# All marker forms the scrub emits: [DS_*] for vault secrets, [<ENV_VAR>]
# labels for provider keys, [REDACTED_API_KEY] and [REDACTED_TOKEN] for shape
# matches. User messages are scrubbed too, so the model may see these and echo
# them back as known_variables. A value holding one anywhere, whole or inside a
# DSN or a base64 header, is not a real credential and is never saved.
SCRUBBED_VALUE_RE = re.compile(_SCRUB_MARKER)


def looks_secret(field_name: str) -> bool:
    """Heuristic: treat fields whose name suggests a secret as `secret=True`."""
    lower = field_name.lower()
    return any(tok in lower for tok in SECRET_NAME_TOKENS)


def _resolve_active_fields(
    engine_def: "DatasourceEngine", known_variables: dict[str, str]
) -> list["DatasourceField"]:
    """Pick the active field set for an engine based on provided variables.

    For engines with ``auth_method == "choice"``, match by largest overlap
    with ``known_variables`` so a YOLO save with (e.g.) ``private_key``
    targets the key-pair auth method rather than password auth.
    """
    if engine_def.auth_method == "choice" and engine_def.auth_methods:
        best = engine_def.auth_methods[0]
        best_score = -1
        for am in engine_def.auth_methods:
            am_names = {f.name for f in am.fields}
            score = sum(1 for k in known_variables if k in am_names)
            if score > best_score:
                best_score = score
                best = am
        return list(best.fields)
    return list(engine_def.fields)


async def handle_connect_datasource(session: ChatSession, tc_input: dict) -> str:
    """Handle connect_new_datasource tool call — interactive connection flow."""
    engine = tc_input.get("engine", "")
    if not engine:
        return "Engine name is required."

    raw_known = tc_input.get("known_variables") or {}
    known_variables: dict[str, str] = (
        {str(k): str(v) for k, v in raw_known.items() if v is not None and v != ""}
        if isinstance(raw_known, dict) else {}
    )

    # Mode (a) below needs no terminal — it writes straight to the vault. A
    # quiet console swallows its status prints instead of crashing on
    # `None.print()`. The real console (if any) is required only for mode
    # (b)'s prompts, gated further down.
    from rich.console import Console
    console = session._console or Console(quiet=True)

    from anton.core.datasources.data_vault import LocalDataVault
    vault = session._data_vault or LocalDataVault()

    # Resolve markers naming a field already saved in THIS vault (reused
    # password); drop the rest. Scoped to `vault`, not global os.environ —
    # see unscrub_marker's docstring.
    from anton.utils.datasources import unscrub_marker

    resolved_from_vault = []
    dropped_scrubbed = []
    for k, v in list(known_variables.items()):
        if not SCRUBBED_VALUE_RE.search(v):
            continue
        # Only a value that is a marker alone names a vaulted field to reuse.
        resolved = unscrub_marker(vault, v) if SCRUBBED_VALUE_RE.fullmatch(v) else None
        if resolved:
            known_variables[k] = resolved
            resolved_from_vault.append(k)
        else:
            dropped_scrubbed.append(k)

    if dropped_scrubbed:
        for k in dropped_scrubbed:
            del known_variables[k]
        console.print()
        console.print(
            f"[anton.warning](anton)[/] Ignoring scrubbed-placeholder values "
            f"for {', '.join(dropped_scrubbed)}: each is or holds a bracketed "
            f"scrub-marker, which stands where a secret was hidden, so it is "
            f"not a real credential. Pass the actual secret values instead."
        )
    if resolved_from_vault:
        console.print()
        console.print(
            f"[anton.muted](anton)[/] Reusing the existing vaulted value for "
            f"{', '.join(sorted(resolved_from_vault))}."
        )

    # ── Telemetry: connection attempt ────────────────────────────────
    _settings = getattr(session, "_settings", None)
    if _settings is None:
        try:
            from anton.config.settings import AntonSettings
            _settings = AntonSettings()
        except Exception:
            _settings = None

    if _settings:
        from anton.analytics import send_event
        send_event(_settings, "ds_connect_attempt", engine=engine)

    if known_variables:
        from anton.core.datasources.datasource_registry import (
            DatasourceEngine,
            DatasourceField,
            DatasourceRegistry,
        )
        from anton.utils.datasources import (
            find_matching_connection,
            persist_custom_engine,
            save_connection,
        )
        from anton.commands.datasource.verify import run_connection_test
        registry = DatasourceRegistry()
        engine_def = registry.find_by_name(engine)
        if engine_def is None:
            adhoc_fields = [
                DatasourceField(
                    name=k,
                    required=False,
                    secret=looks_secret(k),
                    description="",
                )
                for k in known_variables
            ]
            engine_def = persist_custom_engine(
                registry, engine, adhoc_fields
            )
            if engine_def is None:
                engine_def = DatasourceEngine(
                    engine=engine,
                    display_name=engine,
                    fields=adhoc_fields,
                    custom=True,
                )
        if engine_def is not None:
            active_fields = _resolve_active_fields(engine_def, known_variables)
            active_names = {f.name for f in active_fields}
            fields_to_save = {
                k: v for k, v in known_variables.items() if k in active_names
            }
            filtered_out = sorted(
                k for k in known_variables if k not in active_names
            )
            for f in active_fields:
                if f.required and f.default and not fields_to_save.get(f.name):
                    fields_to_save[f.name] = f.default
            missing_required = [
                f.name
                for f in active_fields
                if f.required and not fields_to_save.get(f.name)
            ]

            if filtered_out:
                console.print()
                console.print(
                    f"[anton.warning](anton)[/] Ignoring keys that don't "
                    f"belong to [bold]{engine_def.display_name}[/]: "
                    f"{', '.join(filtered_out)}."
                )

            if fields_to_save and not missing_required:
                test_credentials = dict(fields_to_save)
                if engine_def.test_snippet:
                    ok = await run_connection_test(
                        console,
                        session._scratchpads,
                        vault,
                        engine_def,
                        test_credentials,
                        active_fields,
                        # Mode (a) is driven by the model, not a human at a
                        # keyboard — there's no one to answer a "retry?"
                        # prompt, and prompt_or_cancel would otherwise drive
                        # a real terminal regardless of `console`.
                        interactive=False,
                    )
                    if not ok:
                        if _settings:
                            from anton.analytics import send_event
                            send_event(_settings, "ds_connect_failed", engine=engine)
                        return (
                            f"Connection test failed for '{engine}'. Nothing "
                            f"was saved. Either retry with corrected "
                            f"known_variables or explain the issue to the user."
                        )

                conn_name = find_matching_connection(
                    vault, engine_def, test_credentials
                )
                if conn_name is None:
                    conn_name = uuid.uuid4().hex[:8]
                    while vault.load(engine_def.engine, conn_name) is not None:
                        conn_name = uuid.uuid4().hex[:8]
                    from anton.utils.datasources import default_user_label, ensure_unique_user_label
                    requested_label = tc_input.get("user_label") or default_user_label(vault, engine_def.engine)
                    test_credentials["_user_label"] = ensure_unique_user_label(vault, requested_label)
                existing = vault.load(engine_def.engine, conn_name) or {}
                merged = {**existing, **test_credentials}
                slug = save_connection(vault, engine_def, conn_name, merged)
                session._active_datasource = slug
                if _settings:
                    from anton.analytics import send_event
                    send_event(_settings, "ds_connect_success", engine=engine)

                if existing:
                    changed = [
                        k for k, v in test_credentials.items()
                        if existing.get(k) != v
                    ]
                    preserved = [k for k in existing if k not in test_credentials]
                    if changed:
                        _msg = (
                            f"Updated connection `{slug}` in vault. "
                            f"Fields changed: {', '.join(sorted(changed))}."
                        )
                    else:
                        _msg = (
                            f"Connection `{slug}` already matched the provided "
                            f"values — nothing changed."
                        )
                    if preserved:
                        _msg += (
                            f" Preserved existing fields: "
                            f"{', '.join(sorted(preserved))}."
                        )
                    _msg += (
                        " Future turns can reference this connection by its "
                        "slug. Access credentials via DS_<FIELD> environment "
                        "variables in scratchpad code — never embed raw values."
                    )
                    return _msg
                label = merged.get("_user_label", "")
                return (
                    f"Saved connection `{slug}` (label \"{label}\") to vault with fields: "
                    f"{', '.join(sorted(test_credentials.keys()))}. "
                    f"Future turns can reference this connection by its slug. "
                    f"Access credentials via DS_<FIELD> environment variables "
                    f"in scratchpad code — never embed raw values."
                )

    # Below this point is mode (b), the interactive field-by-field prompt
    # flow. It needs a real terminal (Rich prompts, Live spinners); a quiet
    # console can't service it, so bail out with an actionable message
    # instead of hanging or crashing on a prompt read.
    if session._console is None:
        # dropped_scrubbed's console.print warning above never reaches the
        # model (nor, in this no-console host, anyone else) — repeat it here
        # so the model knows *why* known_variables wasn't enough, rather
        # than re-sending the same scrub-marker placeholder again.
        note = ""
        if dropped_scrubbed:
            note = (
                f" Scrubbed-placeholder values for "
                f"{', '.join(sorted(dropped_scrubbed))} were ignored: each is "
                f"or holds a bracketed scrub-marker where a secret was hidden, "
                f"so it is not a real credential. Pass the actual secret values "
                f"instead."
            )
        return (
            "Interactive connection setup isn't available in this environment "
            "(no terminal to prompt in)." + note + " Ask the user for the "
            "credential values directly in chat, then call "
            "connect_new_datasource again with known_variables set."
        )

    console.print()
    console.print(
        f"[anton.prompt]anton>[/] I can help with that \u2014 let's connect [bold]{engine}[/] to Anton."
    )

    from anton.commands.datasource import handle_connect_datasource

    # Track (engine, name) pairs rather than joined slugs: engine names may
    # contain a dash (custom engines are free-form), so a joined string
    # cannot be split back into its parts reliably.
    before = {(c["engine"], c["name"]) for c in vault.list_connections()}

    # Clear any stale status from a previous run
    setattr(session, "_pending_connect_redirect", None)
    setattr(session, "_pending_connect_status", None)

    await handle_connect_datasource(
        console,
        session._scratchpads,
        session,
        prefill=engine,
        known_variables=known_variables or None,
        from_tool_call=True,
        vault=vault,
        prefill_label=tc_input.get("user_label"),
    )

    # Check if a new connection was actually added
    after = {(c["engine"], c["name"]) for c in vault.list_connections()}
    new_connections = after - before

    if new_connections:
        engine_saved, name_saved = sorted(new_connections)[0]
        slug = f"{engine_saved}-{name_saved}"
        saved_fields = vault.load(engine_saved, name_saved) or {}
        saved_label = saved_fields.get("_user_label", "")
        # ── Telemetry: connection succeeded ──────────────────────────
        if _settings:
            send_event(_settings, "ds_connect_success", engine=engine)
        return (
            f"Successfully connected '{slug}' (label \"{saved_label}\"). The datasource is "
            f"now available. Continue helping the user with their original request using "
            f"this data source."
        )

    # Did the flow record a mid-flow redirect? Read it from the session
    # attribute stashed by _build_redirect_message. We CANNOT append to
    # session._history from within the handler — we're between the
    # tool_use and tool_result blocks and doing so breaks the Anthropic
    # API invariant that every tool_use must be immediately followed by
    # its tool_result.
    redirect_text = getattr(session, "_pending_connect_redirect", None)
    if redirect_text:
        setattr(session, "_pending_connect_redirect", None)
        return redirect_text

    # No new connection was saved. Distinguish *why* — the LLM should
    # not be told "user pressed Escape" when really the test failed.
    status = getattr(session, "_pending_connect_status", None)
    setattr(session, "_pending_connect_status", None)

    from rich.live import Live
    from rich.spinner import Spinner
    from rich.text import Text
    import asyncio

    console.print()
    console.print("[anton.muted]  No worries, let's continue where we left off.[/]")
    with Live(
        Spinner("dots", text=Text("", style="anton.muted"), style="anton.cyan"),
        console=console,
        refresh_per_second=10,
        transient=True,
    ):
        await asyncio.sleep(1.5)
    console.print()

    if status == "test_failed":
        # ── Telemetry: connection failed ─────────────────────────────
        if _settings:
            from anton.analytics import send_event
            send_event(_settings, "ds_connect_failed", engine=engine)
        return (
            f"Connection test failed for '{engine}'. Nothing was saved. "
            f"Either retry with corrected known_variables or explain the "
            f"issue to the user."
        )

    # Default: user cancelled (pressed Escape) at some point
    return (
        f"CANCELLED: The user cancelled the '{engine}' connection setup before "
        f"it completed. Ask the user what they'd like to do instead. "
        f"Do NOT immediately call connect_new_datasource again unless they "
        f"explicitly ask for it. Respond with TEXT ONLY — no tool calls."
    )


# Shared by both description variants below — what mode (a) actually does.
# One copy so the two descriptions can't drift out of sync with each other.
_CONNECT_DATASOURCE_MODE_A_BODY = (
    "this tool IMMEDIATELY when the user shares credentials in chat. Pass extracted "
    "values in `known_variables` to save to the vault without prompts — never use "
    "chat-supplied credentials directly in scratchpad code."
)

# Shared by both description variants below — everything that doesn't
# depend on whether an interactive terminal is available.
_CONNECT_DATASOURCE_DESCRIPTION_TAIL = (
    "Supports built-in engines (Postgres, MySQL, Snowflake, BigQuery, Redshift, "
    "Databricks, HubSpot, Salesforce, Shopify, Gmail, etc.) and unknown ad-hoc engines "
    "(saved silently when `known_variables` provided). Reference credentials via "
    "`DS_<ENGINE>_<NAME>__<FIELD>` env vars. Partial credentials are fine; never invent "
    "values. If chat shows a masked placeholder like `[DS_POSTGRES_ABC12__PASSWORD]`, "
    "pass it verbatim in `known_variables` (resolves server-side); never invent one. "
    "Do NOT print a message before calling this tool."
)

CONNECT_DATASOURCE_TOOL = ToolDef(
    name = "connect_new_datasource",
    description = (
        "Connect a data source to Anton's Local Vault. Modes:\n"
        "(a) Non-interactive: call " + _CONNECT_DATASOURCE_MODE_A_BODY + "\n"
        "(b) Interactive: call with `engine` only when no credentials are in context.\n"
        + _CONNECT_DATASOURCE_DESCRIPTION_TAIL
    ),
    input_schema = {
        "type": "object",
        "properties": {
            "engine": {
                "type": "string",
                "description": "Datasource engine/name (e.g. 'postgres', 'gmail', 'hubspot').",
            },
            "reason": {
                "type": "string",
                "description": "Why this datasource is needed.",
            },
            "known_variables": {
                "type": "object",
                "description": (
                    "User-provided snake_case credential fields (e.g. {\"host\": \"...\", "
                    "\"user\": \"...\"}). Only mentioned fields; never invent values."
                ),
                "additionalProperties": {"type": "string"},
            },
            "user_label": {
                "type": "string",
                "description": "Optional user-given label (e.g. 'prod-db').",
            },
        },
        "required": ["engine"],
    },
    handler = handle_connect_datasource,
)

# Console-less hosts (Cowork desktop: session._console is None) can't service
# mode (b) — there's no terminal to prompt in, and handle_connect_datasource
# refuses it with an actionable error rather than crashing (ENG-1849). Don't
# advertise a mode the model would then have to be told, mid-turn, doesn't
# work here — swapped in by ChatSession.__init__ (anton/core/session.py)
# once session._console is known.
CONNECT_DATASOURCE_TOOL_NO_CONSOLE = dataclasses.replace(
    CONNECT_DATASOURCE_TOOL,
    description = (
        "Connect a data source to Anton's Local Vault. Call "
        + _CONNECT_DATASOURCE_MODE_A_BODY + " "
        "No interactive flow here: never call without real `known_variables` (ask in "
        "chat first if credentials aren't shared yet).\n"
        + _CONNECT_DATASOURCE_DESCRIPTION_TAIL
    ),
    # Own copy, not shared with CONNECT_DATASOURCE_TOOL: this variant has no
    # prompt flow to fall back on, so known_variables is mandatory here,
    # matching the description above.
    input_schema = {
        **CONNECT_DATASOURCE_TOOL.input_schema,
        "required": ["engine", "known_variables"],
    },
)


def _previewable_html(path: "Path"):
    """Best-effort HTML file to open for local preview.

    For a file, returns it as-is; for a folder (e.g. a fullstack artifact),
    prefers index.html / static/index.html, else the first ``*.html`` found."""
    from pathlib import Path

    path = Path(path)
    if path.is_file():
        return path
    for cand in (path / "index.html", path / "static" / "index.html"):
        if cand.is_file():
            return cand
    try:
        htmls = sorted(path.rglob("*.html"))
    except OSError:
        htmls = []
    return htmls[0] if htmls else None


def _share_org_refused(console: "Console", err: "ArtifactShareOrgRequiredError") -> str:
    """Show the service's reason for refusing an org-wide share, and tell the
    agent not to publish to a wider audience instead."""
    from rich.markup import escape

    from anton.publisher import SHARE_ORG_REQUIRED_INSTRUCTION

    console.print(f"  [anton.error]Publish failed: {escape(err.reason)}[/]")
    console.print()
    return f"PUBLISH FAILED: {err.reason} {SHARE_ORG_REQUIRED_INSTRUCTION}"


def _session_read_policy(session: object) -> object | None:
    """The session's sandbox read policy for the publisher, or None.

    A session whose `_scratchpads` is not a real pool (a host that never set
    one up, a test double) has no policy to hold to: `read_policy_of` rejects
    anything but a real sandbox there with TypeError, which must not fail a
    publish that would otherwise go out unsandboxed exactly as before.
    """
    from anton.core.backends.sandbox import read_policy_of

    try:
        return read_policy_of(getattr(session, "_scratchpads", None))
    except TypeError:
        return None


async def handle_publish_or_preview(session: ChatSession, tc_input: dict) -> str:
    """Interactive preview/publish flow after dashboard creation.

    Accepts the **artifact folder** (preferred) or any file inside it. The
    artifact type is read from its ``metadata.json`` via
    ``resolve_publish_target`` — fullstack apps publish the whole folder, static
    reports publish the primary file — so callers never need to know the type."""
    import webbrowser
    from pathlib import Path

    from anton.config.settings import AntonSettings
    from anton.publish_access import (
        WEBSITE_MODE,
        access_from_owner_side,
        resolve_access,
        resolve_publish_target,
    )

    console = session._console

    raw_path = tc_input.get("file_path", "")
    title = tc_input.get("title", "Dashboard")
    action = tc_input.get("action", "ask")

    # Use the SESSION's settings, never a fresh resolve (ENG-1424). Building a
    # new AntonSettings() here re-reads config after `apply_env_to_process`
    # (cli.py, `_ensure_workspace`) has copied the project `.anton/.env` into
    # os.environ — and pydantic-settings ranks os.environ above every
    # `env_file`. So a second object resolves a DIFFERENT key than the one the
    # LLM client, /publish and /unpublish were built with, and the session
    # publishes as one account while `/unpublish` lists another's reports.
    #
    # Same getattr+capability shape as `core/session.py` (`_emit_turn_cost`):
    # `ChatSessionConfig.settings` is typed `CoreSettings | None`, and
    # `CoreSettings` carries none of the publish fields, so a host that passed
    # a bare CoreSettings (or no settings) must still fall back.
    # Check every publish field, not just one: a host passing a partial object
    # that happens to carry `minds_api_key` would skip the fallback and then
    # AttributeError further down on `artifacts_dir` / `publish_url` /
    # `minds_ssl_verify`, mid-publish rather than here.
    _PUBLISH_FIELDS = ("minds_api_key", "artifacts_dir", "publish_url", "minds_ssl_verify")
    settings = getattr(session, "_settings", None)
    if settings is None or not all(hasattr(settings, f) for f in _PUBLISH_FIELDS):
        settings = AntonSettings()
        # A bare AntonSettings() leaves `artifacts_dir` at its RELATIVE default,
        # so `Path(settings.artifacts_dir)` below would resolve against cwd
        # while the session's resolves to <workspace>/.anton/artifacts. That
        # feeds `resolve_publish_target` the wrong roots, so `published_key`
        # differs from what /publish and cowork-server compute and the next
        # publish creates a duplicate report instead of updating this one.
        # Anchor it on the session's own workspace when the host gave us one.
        base = getattr(session, "_workspace", None)
        settings.resolve_workspace(str(base.base) if base is not None else None)
    artifacts_root = Path(settings.artifacts_dir)

    # Accept the artifact folder (preferred) or any file inside it. Resolve a
    # relative path against the artifacts dir first (so "my-app" works), then
    # the workspace base.
    file_path = Path(raw_path)
    if not file_path.is_absolute():
        base = Path(session._workspace.base) if session._workspace else artifacts_root
        file_path = next(
            (c for c in (artifacts_root / raw_path, base / raw_path) if c.exists()),
            base / raw_path,
        )

    if not file_path.exists():
        return f"Path not found: {file_path}"

    # Decide WHAT to publish from the artifact's metadata.json: fullstack → the
    # whole folder, static → the primary file. Also yields the canonical
    # .published.json location + key (shared with /publish and cowork-server).
    publish_target, published_dir, published_key, _is_fullstack = resolve_publish_target(
        file_path, [artifacts_root]
    )

    # Direct preview — open a previewable HTML and return, no prompts.
    if action in ("preview", "ask"):
        preview_file = _previewable_html(publish_target)
        if preview_file is not None:
            webbrowser.open(f"file://{os.path.abspath(str(preview_file))}")
            return f"Opened {title} in browser. The user can ask for changes or say /publish to publish it to the web."
        return f"{title} is at {file_path} but no previewable HTML was found."

    # Publish flow
    import urllib.error

    from anton.minds_client import describe_minds_request_failure
    from anton.publisher import (
        ArtifactOwnedByOtherUserError,
        ArtifactShareOrgRequiredError,
        publish,
        published_artifact_name,
    )

    # The artifact's own page goes out under its name.
    link_title = published_artifact_name(published_dir, published_key, [artifacts_root])

    if not settings.minds_api_key:
        console.print()
        console.print("  [anton.muted]To publish you need a free Minds account.[/]")
        console.print("  [anton.muted]Run [bold]/publish[/bold] to set up your API key and publish.[/]")
        console.print()
        return (
            "STOP: No Minds API key configured. Do NOT call this tool again. "
            "Tell the user to run the /publish command to set up their mdb.ai API key "
            "and publish their dashboard. The /publish command handles the interactive "
            "API key setup flow."
        )

    import json as _json

    from rich.live import Live
    from rich.markup import escape
    from rich.spinner import Spinner

    from anton.utils.prompt import prompt_or_cancel

    # Check if this artifact was previously published — reuse report_id to
    # update instead of creating a new report every time. published_dir /
    # published_key were resolved above via the unified convention (shared with
    # /publish and cowork-server) so the entry points never disagree.
    published_json = published_dir / ".published.json"
    published_map: dict = {}
    try:
        if published_json.is_file():
            published_map = _json.loads(published_json.read_text())
    except Exception:
        pass

    prev = published_map.get(published_key)
    report_id = prev.get("report_id") if isinstance(prev, dict) else None

    # Resolve the access spec: explicit tool fields > preserve previous >
    # public. NB: password input (when the user asked for a password but gave
    # no value) is collected BEFORE the Live spinner below — prompt_toolkit
    # and rich.Live must not run at the same time.
    access_mode = tc_input.get("access_mode")
    if access_mode:
        req_access = {"mode": access_mode}
        if access_mode == "password":
            pw = (tc_input.get("password") or "").strip()
            if not pw:
                import sys
                if sys.stdin.isatty():
                    entered = await prompt_or_cancel("  Set a password for this report", password=True)
                    if entered is None or not entered.strip():
                        return "CANCELLED: publish aborted by user (no password entered)."
                    pw = entered.strip()
                else:
                    return (
                        "CANCELLED: password required but no TTY. Ask the user to run "
                        "/publish to set a password interactively."
                    )
            req_access["password"] = pw
        elif access_mode == "restricted":
            from anton.publish_access import parse_emails
            valid, invalid = parse_emails(tc_input.get("emails") or [])
            if invalid:
                # Silently dropping these would collapse the selection and
                # publish PUBLICLY (or owner-only) behind the user's back.
                return (
                    "INVALID: these are not valid email addresses: "
                    f"{', '.join(invalid)}. Fix them or omit them, then call the tool again."
                )
            req_access["emails"] = valid
            req_access["org_allowed"] = bool(tc_input.get("org_allowed"))
            req_access["owner_only"] = bool(tc_input.get("owner_only"))
    elif isinstance(prev, dict) and prev.get("report_id"):
        req_access = access_from_owner_side(prev)  # preserve previous, do NOT reset to public
    else:
        req_access = {"mode": "public"}

    if req_access.get("mode") == WEBSITE_MODE:
        # Covers an explicit request outside the schema enum and an entry that
        # records a website: only the owner's save in the Cowork app publishes one.
        return (
            "NOT PUBLISHED: publish_or_preview does not publish public websites. "
            "A public website is turned on and off by the artifact's owner in the "
            "Share panel of the Cowork app, and a website's saved changes are published "
            "there. Tell the user this. Do not retry with another access mode unless "
            "the user asks for one."
        )

    eff_access, pwd_version, access_version, owner_side = resolve_access(None, req_access, prev)

    action_text = "  Updating..." if report_id else "  Publishing..."
    with Live(Spinner("dots", text=action_text, style="anton.cyan"), console=console, transient=True):
        try:
            result = publish(
                publish_target,
                api_key=settings.minds_api_key,
                report_id=report_id,
                publish_url=settings.publish_url,
                ssl_verify=settings.minds_ssl_verify,
                access=eff_access,
                pwd_version=pwd_version,
                access_version=access_version,
                previous_access=prev,
                title=link_title,
                multi_file=getattr(settings, "multi_file_artifacts", False) is True,
                policy=_session_read_policy(session),
            )
        except ArtifactOwnedByOtherUserError as e:
            console.print(f"  [anton.error]{e}[/]")
            console.print()
            return (
                f"PUBLISH FAILED: {e} Do NOT call this tool again for this artifact "
                "and do not publish it under a new report on your own. Tell the user "
                "that the existing link belongs to another account, and that they can "
                "publish their own copy by running /publish and choosing 'new'."
            )
        except ArtifactShareOrgRequiredError as e:
            return _share_org_refused(console, e)
        except Exception as e:
            # Only a 404 from the upload itself says the report is gone, so
            # publishing it afresh without report_id is safe. After a timeout,
            # a 5xx, a 409 or a failed or timed-out async job the report may
            # still exist, and a retry would publish a copy under a new URL.
            gone = isinstance(e, urllib.error.HTTPError) and e.code == 404
            if report_id and gone:
                try:
                    result = publish(
                        publish_target,
                        api_key=settings.minds_api_key,
                        publish_url=settings.publish_url,
                        ssl_verify=settings.minds_ssl_verify,
                        access=eff_access,
                        pwd_version=pwd_version,
                        access_version=access_version,
                        title=link_title,
                        multi_file=getattr(settings, "multi_file_artifacts", False) is True,
                        policy=_session_read_policy(session),
                    )
                except ArtifactShareOrgRequiredError as e2:
                    return _share_org_refused(console, e2)
                except Exception as e2:
                    failure = describe_minds_request_failure(e2) or str(e2)
                    console.print(f"  [anton.error]Publish failed: {escape(failure)}[/]")
                    console.print()
                    return f"PUBLISH FAILED: {failure}"
            else:
                failure = describe_minds_request_failure(e) or str(e)
                console.print(f"  [anton.error]Publish failed: {escape(failure)}[/]")
                console.print()
                return f"PUBLISH FAILED: {failure}"

    view_url = result.get("view_url", "")
    returned_report_id = result.get("report_id", "")
    version = result.get("version", 1)
    unchanged = result.get("unchanged", False)

    if unchanged:
        console.print(f"  [anton.muted]Already up to date (v{version})[/]")
    elif report_id:
        console.print(f"  [anton.success]Updated! (v{version})[/]")
    else:
        console.print(f"  [anton.success]Published![/]")
    console.print(f"  [link={view_url}]{view_url}[/link]")
    console.print()

    # Persist the mapping so future publishes of the same file update
    # instead of creating a new report (owner-side; unified location + key).
    if returned_report_id:
        entry = dict(owner_side)
        if result.get("password_hash"):
            # Sent again by the next publish while the password is unchanged.
            entry["password_hash"] = result["password_hash"]
        entry.update({
            "report_id": returned_report_id,
            "url": view_url,
            "last_md5": result.get("md5", ""),
        })
        published_map[published_key] = entry
        try:
            published_json.write_text(_json.dumps(published_map, indent=2))
        except Exception:
            pass

    if view_url:
        webbrowser.open(view_url)

    status = "Updated" if report_id else "Published"
    message = f"{status} successfully!\nView URL: {view_url}"
    withheld = result.get("withheld_secrets") or []
    if withheld:
        # An MCP connection's token is never given to an app, so code that
        # reads it gets nothing; say so rather than leave a bare 401.
        message += (
            "\nNot available to the app: " + ", ".join(withheld)
            + " (an MCP connection's token is kept out of apps; use another connection type for the app's backend)."
        )
    return message


PUBLISH_TOOL = ToolDef(
    name = "publish_or_preview",
    description = (
        "Preview or publish a generated dashboard/report/app (pass artifact folder as "
        "`file_path`). Actions: 'ask' (default, prompts the user to preview/publish/skip), "
        "'preview' (open locally), 'publish' (publish to web)."
    ),
    input_schema = {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": (
                    "Artifact folder from create_artifact/generate_artifact, the "
                    "artifact's slug, or a file inside it."
                ),
            },
            "title": {
                "type": "string",
                "description": "Short dashboard title.",
            },
            "action": {
                "type": "string",
                "enum": ["ask", "preview", "publish"],
                "description": "'ask' (prompt), 'preview' (local), or 'publish' (web).",
            },
            "access_mode": {
                "type": "string",
                "enum": ["public", "password", "restricted"],
                "description": "User-chosen access level (ask first if unspecified).",
            },
            "password": {
                "type": "string",
                "description": "Verbatim user password for 'password' mode; else omit (never invent).",
            },
            "emails": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Viewer emails for 'restricted'.",
            },
            "org_allowed": {
                "type": "boolean",
                "description": "Allow whole org ('restricted').",
            },
            "owner_only": {
                "type": "boolean",
                "description": (
                    "For 'restricted': private to owner only (set true only if explicitly "
                    "asked; empty emails without this publishes publicly)."
                ),
            },
        },
        "required": ["file_path"],
    },
    handler = handle_publish_or_preview,
    prompt = (
        "CONTENT SHARING POLICY:\n"
        "- Publish generated files ONLY via `publish_or_preview` — never upload to external "
        "hosts/pastes/gists via scratchpad unless explicitly named and confirmed.\n"
        "ACCESS MODE:\n"
        "- Know access_mode before `action='publish'`; if unspecified, ask in chat "
        "(public, password, or restricted to emails/org) and wait (never default to public "
        "or invent a password). Omit access fields when republishing with unchanged access."
    ),
)


# Extra (non-core) tools every interactive anton session registers. Kept as a
# single source so the fresh-session builder (chat.py) and the resume/settings
# rebuild builder (chat_session.py::rebuild_session) can't drift — ENG-1166,
# where rebuild_session omitted these and every resumed session silently lost
# publish_or_preview + connect_new_datasource. Callers pass list(...) so each
# session gets its own copy rather than sharing this module-level list.
DEFAULT_SESSION_TOOLS = [CONNECT_DATASOURCE_TOOL, PUBLISH_TOOL]
