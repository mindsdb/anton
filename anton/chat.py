from __future__ import annotations

import asyncio
import atexit
import os
import shutil
import tempfile
import urllib.error
from urllib.parse import quote
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import anthropic

from anton.clipboard import (
    PastedImageRegistry,
    cleanup_old_uploads,
    grab_clipboard,
    is_clipboard_supported,
    parse_dropped_paths as _parse_dropped_paths,
    replace_at_image_paths,
    save_clipboard_image,
)
from anton.core.llm.tracing import HARNESS_ANTON, SURFACE_CLI
from anton.core.session import ChatSession, ChatSessionConfig, _is_provider_auth_error
from anton.core.llm.prompt_builder import SystemPromptContext
from anton.core.llm.provider import (
    EndpointConfigurationError,
    ModelUnavailableError,
    WorkspaceReadOnlyError,
    TokenLimitExceeded,
    StreamAskUser,
    StreamComplete,
    StreamContextCompacted,
    StreamTaskProgress,
    StreamTextDelta,
    StreamToolResult,
    StreamToolUseDelta,
    StreamToolUseEnd,
    StreamToolUseStart,
)
from anton.checks import TokenLimitInfo, TokenLimitStatus, check_minds_token_limits
from anton.commands.setup import (
    handle_setup,
    handle_setup_models,
)
from anton.commands.ui import handle_explain, handle_theme, print_slash_help, make_completer
from anton.commands.ui import SKILLS_COMMANDS, THEME_COMMANDS, SHARE_COMMANDS, COMMANDS

from anton.utils.clipboard import (
    ImageRefLexer,
    ImageTooLargeError,
    attach_image_path_detector,
    build_image_ref_message,
    ensure_clipboard,
    format_clipboard_image_message,
    format_file_message,
    human_size,
    make_image_paste_bindings,
)
from anton.chat_session import build_runtime_context, rebuild_session
from anton.commands.session import handle_resume
from anton.commands.datasource import (
    handle_list_data_sources,
    handle_remove_data_source,
    handle_connect_datasource,
    handle_test_datasource,
)
from anton.commands.skills import (
    handle_skill_remove,
    handle_skill_save,
    handle_skill_show,
    handle_skills_list,
)
from anton.commands.share import handle_share_export, handle_share_import, handle_share_status, handle_share_history
from anton.tools import DEFAULT_SESSION_TOOLS
from anton.utils.prompt import (
    prompt_or_cancel,
    prompt_minds_api_key,
)

from anton.minds_client import (
    normalize_minds_url,
    describe_minds_connection_error,
    describe_minds_request_failure,
    list_minds,
    list_datasources,
    resolve_and_probe,
)
from anton.core.datasources.data_vault import LocalDataVault
from anton.utils.datasources import (
    register_secret_vars,
)
from anton.core.datasources.datasource_registry import (
    DatasourceRegistry,
)

from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.shortcuts import CompleteStyle
from prompt_toolkit.styles import Style as PTStyle
from rich.markup import escape
from rich.prompt import Prompt
from anton.memory.manage import MemoryManage, MEMORY_COMMANDS
from anton.commands.goal import parse_goal_args, run_goal_loop

if TYPE_CHECKING:
    from rich.console import Console

    from anton.config.settings import AntonSettings
    from anton.core.backends.base import Cell, ScratchpadRuntime
    from anton.core.memory.episodes import EpisodicMemory
    from anton.workspace import Workspace


async def _handle_connect(
    console: Console,
    settings: AntonSettings,
    workspace: Workspace,
    state: dict,
    self_awareness,
    cortex,
    session: ChatSession,
    episodic: EpisodicMemory | None = None,
) -> ChatSession:
    """Connect to a Minds server: select a Mind, then optionally a datasource."""
    global_ws = _global_vault(console)

    console.print()

    # --- Prompt for URL and API key (use saved values as defaults) ---
    saved_url = normalize_minds_url(settings.minds_url)
    minds_url = await prompt_or_cancel("(anton) Minds server URL", default=saved_url)
    if minds_url is None:
        return session
    minds_url = normalize_minds_url(minds_url)

    saved_key = settings.minds_api_key or ""
    api_key = await prompt_minds_api_key(
        console,
        current_key=saved_key,
        allow_empty_keep=True,
    )
    if not api_key:
        console.print("[anton.error]API key is required.[/]")
        console.print()
        return session

    ssl_verify = settings.minds_ssl_verify

    # --- Try to connect ---
    minds = None
    while minds is None:
        console.print()
        console.print(f"[anton.muted]Connecting to {minds_url}...[/]")
        try:
            minds = list_minds(minds_url, api_key, verify=ssl_verify)
            break
        except (urllib.error.URLError, urllib.error.HTTPError) as err:
            headline, advice = describe_minds_connection_error(err)
            console.print(f"[anton.error]{headline}[/]")
            console.print(f"[anton.muted]{advice}[/]")
        except Exception as err:
            headline, advice = describe_minds_connection_error(err)
            console.print(f"[anton.error]{headline}[/]")
            console.print(f"[anton.muted]{advice}[/]")

        console.print()
        console.print("  Recovery options:")
        console.print("    [bold]1[/]  Reconfigure API key")
        console.print("    [bold]2[/]  Retry without SSL verification")
        console.print("    [bold]q[/]  Back")
        console.print()

        action = await prompt_or_cancel("(anton) Select", choices=["1", "2", "q"], default="q")
        if action is None or action == "q":
            console.print("[anton.muted]Aborted.[/]")
            console.print()
            return session
        if action == "1":
            new_key = await prompt_minds_api_key(
                console,
                current_key=api_key,
                allow_empty_keep=False,
            )
            if new_key is None:
                console.print("[anton.muted]API key unchanged.[/]")
                continue
            api_key = new_key
            ssl_verify = settings.minds_ssl_verify
            continue

        ssl_verify = False

    if not minds:
        console.print("[anton.warning]No minds found on this server.[/]")
        console.print()
        return session

    # --- Select a Mind ---
    console.print()
    console.print("[anton.cyan]Available minds:[/]")
    for i, mind in enumerate(minds, 1):
        name = mind.get("name", "?")
        ds_list = mind.get("datasources", [])
        ds_count = len(ds_list)
        ds_label = (
            f"{ds_count} datasource{'s' if ds_count != 1 else ''}"
            if ds_count
            else "no datasources"
        )
        console.print(f"    [bold]{i}[/]  {name} [dim]({ds_label})[/]")
    console.print()

    choices = [str(i) for i in range(1, len(minds) + 1)]
    pick = await prompt_or_cancel("(anton) Select mind", choices=choices)
    if pick is None:
        return session
    selected_mind = minds[int(pick) - 1]
    mind_name = selected_mind.get("name", "")

    # --- Datasource selection within the mind ---
    mind_datasources = selected_mind.get("datasources", [])
    ds_name = ""
    ds_engine = ""

    if len(mind_datasources) > 1:
        console.print()
        console.print(f"[anton.cyan]Datasources in mind '{mind_name}':[/]")
        for i, ds_ref in enumerate(mind_datasources, 1):
            # datasource refs may be strings or dicts
            ref_name = ds_ref if isinstance(ds_ref, str) else ds_ref.get("name", "?")
            console.print(f"    [bold]{i}[/]  {ref_name}")
        console.print()
        ds_choices = [str(i) for i in range(1, len(mind_datasources) + 1)]
        ds_pick = await prompt_or_cancel("(anton) Select datasource", choices=ds_choices)
        if ds_pick is None:
            return session
        picked_ds = mind_datasources[int(ds_pick) - 1]
        ds_name = picked_ds if isinstance(picked_ds, str) else picked_ds.get("name", "")
    elif len(mind_datasources) == 1:
        picked_ds = mind_datasources[0]
        ds_name = picked_ds if isinstance(picked_ds, str) else picked_ds.get("name", "")
        console.print(f"[anton.muted]Auto-selected datasource: {ds_name}[/]")

    if ds_name:
        try:
            all_datasources = list_datasources(
                minds_url, api_key, verify=ssl_verify
            )
            for ds in all_datasources:
                if ds.get("name") == ds_name:
                    ds_engine = ds.get("engine", "unknown")
                    break
        except Exception:
            ds_engine = "unknown"

    # --- Persist to global ~/.anton/.env ---
    global_ws.set_secret("ANTON_MINDS_API_KEY", api_key)
    global_ws.set_secret("ANTON_MINDS_URL", minds_url)
    global_ws.set_secret("ANTON_MINDS_MIND_NAME", mind_name)
    global_ws.set_secret("ANTON_MINDS_DATASOURCE", ds_name)
    global_ws.set_secret("ANTON_MINDS_DATASOURCE_ENGINE", ds_engine)
    global_ws.set_secret("ANTON_MINDS_SSL_VERIFY", "true" if ssl_verify else "false")

    settings.minds_api_key = api_key
    settings.minds_url = minds_url
    settings.minds_mind_name = mind_name
    settings.minds_datasource = ds_name
    settings.minds_datasource_engine = ds_engine
    settings.minds_ssl_verify = ssl_verify

    console.print()
    status = f"[anton.success]Selected mind: {mind_name}[/]"
    if ds_name:
        status += f" [anton.success]| datasource: {ds_name} ({ds_engine})[/]"
    console.print(status)

    # --- Test if the Minds server also supports LLM endpoints ---
    # (silenced: was printing "Testing LLM endpoints..." and "not available" messages)
    models, llm_result = resolve_and_probe(minds_url, api_key, verify=ssl_verify)

    # A 429 proves the endpoint is THERE — it answered, it just throttled this
    # probe. Treating it as unavailable dropped a throttled-but-valid MindsHub
    # endpoint and fell through to the BYOK prompt (#317 review); the previous
    # truthy "rate_limited" string had adopted it.
    llm_available = llm_result.ok or llm_result.rate_limited

    if not llm_available and llm_result.error:
        console.print(
            f"[anton.muted]Minds LLM endpoints unavailable "
            f"({escape(llm_result.error)}) — keeping the current LLM provider.[/]"
        )
    elif llm_result.rate_limited:
        console.print(
            "[anton.muted]Minds LLM endpoints are rate-limited right now — "
            "using them anyway; limits clear on their own.[/]"
        )

    if llm_available:
        console.print(
            "[anton.success]LLM endpoints available — using Minds server as LLM provider.[/]"
        )
        settings.planning_provider = "openai-compatible"
        settings.coding_provider = "openai-compatible"
        settings.planning_model = models.planning
        settings.coding_model = models.coding
        # openai_api_key and openai_base_url are derived at runtime from
        # minds_api_key and minds_url via model_post_init — no need to persist them.
        settings.model_post_init(None)
        global_ws.set_secret("ANTON_PLANNING_PROVIDER", "openai-compatible")
        global_ws.set_secret("ANTON_CODING_PROVIDER", "openai-compatible")
        global_ws.set_secret("ANTON_PLANNING_MODEL", models.planning)
        global_ws.set_secret("ANTON_CODING_MODEL", models.coding)
    else:
        # Check if Anthropic key is already configured
        has_anthropic = settings.anthropic_api_key or os.environ.get(
            "ANTHROPIC_API_KEY"
        )
        if not has_anthropic:
            anthropic_key = Prompt.ask("Anthropic API key (for LLM)", console=console)
            if anthropic_key.strip():
                anthropic_key = anthropic_key.strip()
                settings.anthropic_api_key = anthropic_key
                settings.planning_provider = "anthropic"
                settings.coding_provider = "anthropic"
                settings.planning_model = "claude-sonnet-4-6"
                settings.coding_model = "claude-haiku-4-5-20251001"
                global_ws.set_secret("ANTON_ANTHROPIC_API_KEY", anthropic_key)
                global_ws.set_secret("ANTON_PLANNING_PROVIDER", "anthropic")
                global_ws.set_secret("ANTON_CODING_PROVIDER", "anthropic")
                global_ws.set_secret("ANTON_PLANNING_MODEL", "claude-sonnet-4-6")
                global_ws.set_secret("ANTON_CODING_MODEL", "claude-haiku-4-5-20251001")
                console.print("[anton.success]Anthropic API key saved.[/]")
            else:
                console.print(
                    "[anton.warning]No API key provided — LLM calls will not work.[/]"
                )

    global_ws.apply_env_to_process()
    console.print()

    return await rebuild_session(
        settings=settings,
        state=state,
        self_awareness=self_awareness,
        cortex=cortex,
        workspace=workspace,
        console=console,
        episodic=episodic,
    )


def _is_publishable_html(html_path: Path, output_dir: Path) -> bool:
    """Check if an HTML file is publishable.

    Returns False if:
    - HTML is in a subdirectory that contains .py files (fullstack app)

    Returns True if:
    - HTML is in the root of output/
    - HTML is in a subdirectory without any .py files
    """
    if html_path.parent == output_dir:
        return True

    parent_dir = html_path.parent
    has_py_files = any(parent_dir.glob("*.py"))
    return not has_py_files


def _extract_html_title(path, re_module) -> str:
    """Extract <title> content from an HTML file. Returns '' if not found."""
    try:
        # Read only the first 4KB — title is always near the top
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            head = f.read(4096)
        m = re_module.search(r"<title[^>]*>(.*?)</title>", head, re_module.IGNORECASE | re_module.DOTALL)
        return m.group(1).strip() if m else ""
    except Exception:
        return ""


async def _handle_remote(
    console: Console,
    settings,
) -> None:
    """Handle /remote command — provision or check status of remote scratchpad."""
    console.print()

    _global_ws = _global_vault(console)

    # Ensure minds API key — same flow as /publish
    if not settings.minds_api_key:
        import webbrowser
        from anton.utils.prompt import prompt_or_cancel

        console.print("  [anton.muted]To use remote scratchpad you need a free Minds account.[/]")
        console.print()
        has_key = await prompt_or_cancel(
            "  Do you have a MindsHub API key?",
            choices=["y", "n"],
            choices_display="y/n",
            default="y",
        )
        if has_key is None:
            console.print()
            return
        if has_key.lower() == "n":
            # Strip /api/v1 suffix if present.
            base_url = settings.minds_url.rstrip("/").removesuffix("/api/v1")
            webbrowser.open(
                f"{base_url}/auth/realms/mindsdb/protocol/openid-connect/registrations"
                "?client_id=public-client&response_type=code&scope=openid"
                f"&redirect_uri={quote(base_url, safe='')}"
            )
            console.print()

        api_key_input = await prompt_or_cancel("  API key", password=True)
        if api_key_input is None or not api_key_input.strip():
            console.print()
            return
        api_key_input = api_key_input.strip()
        settings.minds_api_key = api_key_input

        _global_ws.set_secret("ANTON_MINDS_API_KEY", api_key_input)
        console.print()

    # If an API key is provided, set the backend to remote backend
    if settings.minds_api_key:
        _global_ws.set_secret("ANTON_BACKEND", "remote")

    # Save and confirm
    console.print(f"  [anton.success]Remote scratchpad ready![/]")
    console.print(f"  [link={settings.minds_url}]{settings.minds_url}[/link]")
    console.print()


def _vault_key_of(ws):
    """The vault's stored key, parsed the way pydantic-settings parsed it."""
    from anton.workspace import vault_key

    return vault_key(ws.env_path)


#: The folder that stands in for the home folder in `_global_vault` while
#: this run missed ``~/.anton/.env``, made at the first call that needs it.
_HOME_STAND_IN: Path | None = None


def _global_vault(console: Console):
    """The global workspace vault (``~/.anton/.env``) — the CLI's identity file.

    Every other ``ANTON_MINDS_API_KEY`` writer targets this file: ``cli.py``'s
    ``_setup_minds`` / ``_setup_other_provider`` (via ``_onboard``),
    ``setup_search``, ``_handle_connect``, ``_handle_remote``, and
    ``commands/setup.py`` (``/llm``).
    ``/publish`` was the only writer using the PROJECT vault, and
    ``_ensure_workspace`` promotes the project vault into ``os.environ`` *before*
    the global one — so under ``apply_env_to_process``'s only-if-unset rule the
    minority file became the publish identity while everything else kept using
    the global one (ENG-1424).

    While this run missed ``~/.anton/.env`` (`home_settings_unread`), as when
    the start refused ``~/.anton``, a save there would refuse, so this returns
    the vault of one folder of this run's instead, made at the first call
    with ``tempfile.mkdtemp`` and removed at exit. That folder stands in for
    the home folder itself, so what setup saves lands in its ``.anton/.env``
    and in ``os.environ``: the key works for this run, and nothing is
    written to the refused folder or to a shared name in the temp folder.
    One line on ``console`` says so, once, as the terms and first-run steps
    say they saved nothing.

    It does the same while the settings leave ``~/.anton/.env`` out, judged
    now (`env_refusal`), such as the user's link to a file another account
    can write, which a save refuses
    (`anton.config.settings.env_text_to_rewrite`): setup would otherwise
    stop on that refusal.
    """
    from anton.config.settings import env_refusal, home_settings_unread
    from anton.utils.private_dir import anton_dir_refused
    from anton.workspace import Workspace as _W

    global _HOME_STAND_IN
    unread = home_settings_unread()
    home_env_refused = None if unread else env_refusal(Path.home() / ".anton" / ".env")
    if not unread and home_env_refused is None:
        return _W(Path.home())
    if _HOME_STAND_IN is None:
        _HOME_STAND_IN = Path(tempfile.mkdtemp(prefix="anton-home-"))
        atexit.register(shutil.rmtree, _HOME_STAND_IN, ignore_errors=True)
        if anton_dir_refused(Path.home() / ".anton"):
            line = "~/.anton was refused when anton started, so what you set up here holds for this run only."
        elif unread:
            # Passed over (`left_unread`): the user may be able to read it, as
            # root's file that its group or others can write, and it may be a
            # link an administrator made, which the checks take as root's.
            line = (
                "~/.anton/.env belongs to root or an administrator, as running anton with sudo can leave it, "
                "and anton doesn't read it, so what you set up here holds for this run only."
            )
        else:
            line = f"{escape(str(home_env_refused.strerror))}. What you set up here holds for this run only."
        console.print(f"[anton.muted]  {line}[/]")
    return _W(_HOME_STAND_IN)


def _persist_key_best_effort(console, value: str, *, what: str) -> None:
    """Write the publish key to the global vault, never at the cost of the turn.

    Persistence is bookkeeping; the publish already succeeded (or already
    failed). An unwritable ``$HOME`` — a container run as a uid with no home,
    a read-only mount — used to be impossible to hit here because the write
    went to ``<cwd>/.anton``, which the CLI had just created itself. Against
    ``~/.anton`` it is reachable, and an escaping OSError would take out the
    whole turn: nothing between here and ``_chat_loop``'s ``except
    KeyboardInterrupt`` catches it, so the user would lose the success message
    AND the view URL, and ``.published.json`` further down would never record
    the report id — making the next /publish create a duplicate report instead
    of updating this one.
    """
    try:
        if value:
            _global_vault(console).set_secret("ANTON_MINDS_API_KEY", value)
        else:
            # REMOVE the entry rather than writing `ANTON_MINDS_API_KEY=`. An
            # empty value is still a value: it outranks a real key in a
            # lower-precedence file, and `core/backends/local.py` tests
            # membership rather than truthiness when deriving the scratchpad's
            # OPENAI_API_KEY, so a child would get an empty credential and an
            # auth error instead of falling through.
            _global_vault(console).remove_secret("ANTON_MINDS_API_KEY")
    except (OSError, ValueError) as exc:
        console.print(
            f"  [anton.warning]Could not {what} in ~/.anton/.env: {escape(str(exc))}[/]"
        )


async def _handle_publish(
    console: Console,
    settings,
    file_arg: str = "",
) -> None:
    """Handle /publish command — publish an HTML report to the web."""
    import json
    import webbrowser
    from pathlib import Path

    from anton.publish_access import (
        prompt_access,
        resolve_access,
        resolve_publish_target,
    )
    from anton.publisher import (
        ArtifactOwnedByOtherUserError,
        ArtifactShareOrgRequiredError,
        publish,
        published_artifact_name,
    )

    console.print()

    key_entered_this_session = False

    # 1. Ensure Minds API key is available
    if not settings.minds_api_key:
        console.print("  [anton.muted]To publish dashboards you need a free Minds account.[/]")
        console.print()
        has_key = await prompt_or_cancel(
            "  Do you have a MindsHub API key?",
            choices=["y", "n"],
            choices_display="y/n",
            default="y",
        )
        if has_key is None:
            console.print()
            return
        if has_key.lower() == "n":
            webbrowser.open(
                "https://auth.mindshub.ai/auth/realms/mindsdb/protocol/openid-connect/registrations"
                "?client_id=public-client&response_type=code&scope=openid"
                "&redirect_uri=https%3A%2F%2Fconsole.mindshub.ai"
            )
            console.print()

        api_key = await prompt_or_cancel("  API key", password=True)
        if api_key is None or not api_key.strip():
            console.print()
            return
        api_key = api_key.strip()
        settings.minds_api_key = api_key
        # Only a key the user typed here is ours to persist. One that arrived
        # from an existing config file already has an owner — copying it into
        # ~/.anton/.env creates a second, unmanaged copy that no sign-out path
        # in any repo scrubs (cowork's Sign out clears ~/.cowork/.env only), so
        # the desktop user who signs out would leave a live credential behind
        # and the CLI would keep publishing as the account they just left.
        key_entered_this_session = True
        # Held in memory only until the publish call below returns. Persisting
        # here wrote a key that had never been near an auth round-trip, so a
        # typo landed in ~/.anton/.env — and since the 401 handler cleared the
        # PROJECT vault rather than this one, it was never cleaned up: every
        # later run found a key present, skipped this prompt, and 401'd
        # forever. That is STRC-987, re-broken by the eager write removed here.
        console.print()

    # 2. Find the HTML file or fullstack artifact to publish
    import re

    from anton.core.artifacts import ArtifactStore
    from anton.publisher import FULLSTACK_ARTIFACT_TYPES

    # Search the new artifacts/<slug>/ tree (recursive — each artifact
    # owns its own subfolder). The legacy `.anton/output/` flat
    # directory is no longer scanned; users move old files into a
    # proper artifact subfolder if they still want them publishable.
    artifacts_root = Path(settings.artifacts_dir)
    store = ArtifactStore(artifacts_root)

    def _make_candidate(path: Path) -> tuple[str, Path, str, str] | None:
        """Resolve a user-supplied path to (label, target, kind, file_key).

        Returns None when the path isn't publishable. `kind` is "html" or
        "fullstack"; `file_key` is the entry used in `.published.json`.
        """
        if path.is_dir():
            slug = path.name
            artifact = store.open(slug)
            if artifact and artifact.type in FULLSTACK_ARTIFACT_TYPES:
                return (artifact.name or slug, path, "fullstack", f"{slug}/")
            return None
        if path.is_file() and path.suffix.lower() in {".html", ".htm"}:
            # If the file lives inside a fullstack artifact (e.g.
            # `my-app/static/index.html`), publish the whole artifact folder
            # rather than the orphaned frontend — the `.py`-based heuristic in
            # `_is_publishable_html` can't see `backend.py` one level up.
            try:
                rel = path.relative_to(artifacts_root)
                owner_slug = rel.parts[0] if len(rel.parts) > 1 else None
            except ValueError:
                owner_slug = None
            if owner_slug:
                owner = store.open(owner_slug)
                if owner and owner.type in FULLSTACK_ARTIFACT_TYPES:
                    folder = artifacts_root / owner_slug
                    return (owner.name or owner_slug, folder, "fullstack", f"{owner_slug}/")
            if not _is_publishable_html(path, artifacts_root):
                return None
            title = _extract_html_title(path, re)
            try:
                rel_key = path.relative_to(artifacts_root).as_posix()
            except ValueError:
                rel_key = path.name
            return (title or path.name, path, "html", rel_key)
        return None

    if file_arg:
        target_path = Path(file_arg)
        if not target_path.is_absolute():
            # Resolve relative to artifacts_root first (so `/publish my-app` works
            # when there's an artifact slug), then fall back to workspace_path.
            candidate_root = artifacts_root / file_arg
            if candidate_root.exists():
                target_path = candidate_root
            else:
                target_path = Path(settings.workspace_path) / file_arg

        candidate = _make_candidate(target_path)
        if candidate is None:
            console.print(f"  [anton.warning]Not publishable: {target_path}[/]")
            console.print()
            return
        label, target, kind, file_key = candidate
    else:
        candidates: list[tuple[str, Path, str, str]] = []

        if artifacts_root.is_dir():
            # Fullstack artifacts — one entry per artifact folder. Collect slugs
            # first so the HTML scan below can skip files inside these directories.
            fullstack_slugs: set[str] = set()
            for child in artifacts_root.iterdir():
                if not child.is_dir():
                    continue
                artifact = store.open(child.name)
                if artifact and artifact.type in FULLSTACK_ARTIFACT_TYPES:
                    fullstack_slugs.add(child.name)
                    candidates.append(
                        (artifact.name or child.name, child, "fullstack", f"{child.name}/")
                    )

            # HTML reports — recursive scan, mtime-sorted.
            # Skip files that live inside a fullstack artifact directory (e.g.
            # static/index.html) — those are already represented by the entry above.
            for f in artifacts_root.rglob("*.html"):
                try:
                    rel = f.relative_to(artifacts_root)
                    if rel.parts[0] in fullstack_slugs:
                        continue
                except ValueError:
                    pass
                if not _is_publishable_html(f, artifacts_root):
                    continue
                title = _extract_html_title(f, re)
                rel_key = f.relative_to(artifacts_root).as_posix()
                candidates.append((title or f.name, f, "html", rel_key))

        candidates.sort(
            key=lambda c: c[1].stat().st_mtime if c[1].exists() else 0,
            reverse=True,
        )

        if not candidates:
            console.print(f"  [anton.warning]Nothing publishable under {artifacts_root}/[/]")
            console.print()
            return

        PAGE_SIZE = 10
        offset = 0

        while True:
            page = candidates[offset:offset + PAGE_SIZE]
            has_more = offset + PAGE_SIZE < len(candidates)

            console.print("  [anton.cyan]Available reports:[/]")
            console.print()
            for i, (lbl, path, kind, _key) in enumerate(page, offset + 1):
                try:
                    rel_path = path.relative_to(artifacts_root).as_posix()
                except ValueError:
                    rel_path = path.name
                tag = "  [anton.muted][fullstack][/]" if kind == "fullstack" else ""
                console.print(f"  [bold]{i}[/]  {lbl}{tag}  [anton.muted]{rel_path}[/]")

            if has_more:
                console.print(f"\n  [anton.muted]m  Show more ({len(candidates) - offset - PAGE_SIZE} remaining)[/]")

            console.print()
            choice = await prompt_or_cancel("  Select", default="1")
            if choice is None:
                console.print()
                return

            if choice.strip().lower() == "m" and has_more:
                offset += PAGE_SIZE
                console.print()
                continue

            try:
                idx = int(choice) - 1
                if idx < 0 or idx >= len(candidates):
                    raise ValueError
                label, target, kind, file_key = candidates[idx]
                break
            except (ValueError, IndexError):
                console.print("  [anton.warning]Invalid choice.[/]")
                console.print()
                return

    if not target.exists():
        console.print(f"  [anton.warning]Path not found: {target}[/]")
        console.print()
        return

    # HTML safety check — fullstack targets are pre-validated via metadata.
    if kind == "html" and not _is_publishable_html(target, artifacts_root):
        console.print("  [anton.error]Cannot publish this HTML file:[/]")
        console.print("  It is in a directory with Python files (fullstack application).")
        console.print("  Only standalone HTML reports can be published.")
        console.print()
        return

    # 3. Resolve where .published.json lives (unified convention) + read prev.
    _t, published_dir, published_key, _fs = resolve_publish_target(target, [artifacts_root])
    link_title = published_artifact_name(published_dir, published_key, [artifacts_root])
    published_json = published_dir / ".published.json"
    published_map = {}
    try:
        if published_json.is_file():
            published_map = json.loads(published_json.read_text(encoding="utf-8"))
    except Exception:
        pass
    prev = published_map.get(published_key)

    # Back-compat: legacy /publish wrote a single root map keyed by relative path.
    if not prev:
        legacy_json = artifacts_root / ".published.json"
        try:
            if legacy_json.is_file():
                legacy_map = json.loads(legacy_json.read_text(encoding="utf-8"))
                legacy_entry = legacy_map.get(file_key)
                if isinstance(legacy_entry, dict) and legacy_entry.get("report_id"):
                    prev = legacy_entry  # carry over report_id/url/last_md5/access
        except Exception:
            pass

    report_id = None
    if prev and prev.get("report_id"):
        _mode = prev.get("mode", "public")
        _badge = {"password": " 🔒 password", "restricted": " 👥 restricted"}.get(_mode, "")
        console.print(f"  [anton.muted]Previously published: {prev.get('url', '')}{_badge}[/]")
        update_choice = await prompt_or_cancel(
            "  Update existing report, or publish as new?",
            choices=["update", "new", "u", "n"],
            choices_display="update/new",
            default="update",
        )
        if update_choice is None:
            console.print()
            return
        if update_choice in ("update", "u"):
            report_id = prev["report_id"]
        else:
            prev = None  # publish as new → do not inherit versions/access

    # 3b. Collect access mode from the user.
    access = await prompt_access(
        prompt_or_cancel, previous=prev, allow_keep=bool(report_id and prev),
    )
    if access is None:
        console.print()
        return

    eff_access, pwd_version, access_version, owner_side = resolve_access(None, access, prev)

    # 4. Publish
    from rich.live import Live
    from rich.spinner import Spinner

    action_text = "  Updating..." if report_id else "  Publishing..."
    with Live(Spinner("dots", text=action_text, style="anton.cyan"), console=console, transient=True):
        try:
            result = publish(
                target,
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
            )
        except Exception as e:
            import urllib.error
            if isinstance(e, ArtifactOwnedByOtherUserError):
                console.print(f"  [anton.error]{e}[/]")
                console.print(
                    "  [anton.muted]Nothing was published; the existing link belongs "
                    "to another account. Run /publish again and choose 'new' to "
                    "publish your own copy.[/]"
                )
            elif isinstance(e, ArtifactShareOrgRequiredError):
                console.print(f"  [anton.error]Publish failed: {escape(e.reason)}[/]")
            elif isinstance(e, urllib.error.HTTPError) and e.code == 401:
                failure = describe_minds_request_failure(e) or str(e)
                console.print(f"  [anton.error]Publish failed: {escape(failure)}[/]")
                rejected = settings.minds_api_key
                settings.minds_api_key = None
                # Clear it where it is WRITTEN — but only if the global vault is
                # actually what supplied the rejected key. The chain has four
                # files and ~/.cowork/.env outranks ~/.anton/.env, so a session
                # can be running a key this vault does not hold: blanking it
                # unconditionally destroys an unrelated working key AND leaves
                # the one that really 401'd in place, making the lock-out
                # permanent instead of fixing it (ENG-1424).
                if key_entered_this_session:
                    # Typed at the prompt above and never persisted (that is the
                    # STRC-987 fix), so there is nothing on disk to clear. The
                    # in-memory reset alone re-prompts on the next /publish.
                    console.print("  [anton.error]Invalid API key — run /publish again to enter a new one.[/]")
                elif _vault_key_of(_global_vault(console)) == rejected:
                    _persist_key_best_effort(console, "", what="clear the rejected key")
                    console.print("  [anton.error]Invalid API key — run /publish again to enter a new one.[/]")
                else:
                    # It came from a file we do not own. Say where to look rather
                    # than deleting a key we cannot prove is the bad one.
                    console.print(
                        "  [anton.error]The API key this session is using was rejected.[/]"
                    )
                    console.print(
                        "  [anton.muted]It did not come from ~/.anton/.env, so /publish "
                        "cannot clear it — check ~/.cowork/.env, .anton/.env in this "
                        "project, a .env in this folder, or an exported "
                        "ANTON_MINDS_API_KEY.[/]"
                    )
            else:
                failure = describe_minds_request_failure(e) or str(e)
                console.print(f"  [anton.error]Publish failed: {escape(failure)}[/]")
            console.print()
            return

    # Persist the key now that we know it works — to the GLOBAL vault, so the
    # CLI keeps one identity file instead of a frozen per-project snapshot that
    # goes stale on the next key rotation and then outranks the current key for
    # publishing alone (ENG-1424). Only if the user typed it here: see the note
    # at the prompt above.
    if key_entered_this_session:
        _persist_key_best_effort(
            console, settings.minds_api_key, what="save your API key"
        )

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

    _mode = owner_side.get("mode", "public")
    if _mode == "password":
        console.print("  [anton.muted]🔒 Password-protected[/]")
    elif _mode == "restricted":
        _n = len(owner_side.get("emails", []))
        _org = " · org allowed" if owner_side.get("org_allowed") else ""
        console.print(f"  [anton.muted]👥 Restricted · {_n} emails{_org}[/]")
    console.print()

    # 5. Save mapping (owner-side; new unified location + key).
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
            published_json.write_text(json.dumps(published_map, indent=2), encoding="utf-8")
        except Exception:
            pass

    if view_url:
        webbrowser.open(view_url)




async def _handle_unpublish(
    console: Console,
    settings,
    workspace,
) -> None:
    """Handle /unpublish command — list published reports and delete one."""
    from anton.publisher import list_published, unpublish

    console.print()

    # 1. Ensure Minds API key is available
    if not settings.minds_api_key:
        console.print("  [anton.warning]No Minds API key configured. Run /publish first.[/]")
        console.print()
        return

    # 2. Fetch published reports
    from rich.live import Live
    from rich.spinner import Spinner

    reports = []
    with Live(Spinner("dots", text="  Loading published reports...", style="anton.cyan"), console=console, transient=True):
        try:
            reports = list_published(
                api_key=settings.minds_api_key,
                publish_url=settings.publish_url,
                ssl_verify=settings.minds_ssl_verify,
            )
        except Exception as e:
            failure = describe_minds_request_failure(e) or str(e)
            console.print(f"  [anton.error]Failed to list reports: {escape(failure)}[/]")
            console.print()
            return

    if not reports:
        console.print("  [anton.muted]No published reports found.[/]")
        console.print()
        return

    # 3. Display paginated list
    PAGE_SIZE = 10
    offset = 0

    while True:
        page = reports[offset:offset + PAGE_SIZE]
        has_more = offset + PAGE_SIZE < len(reports)

        console.print("  [anton.cyan]Published reports:[/]")
        console.print()
        for i, r in enumerate(page, offset + 1):
            title = r.get("title", "Untitled")
            url = r.get("view_url", "")
            console.print(f"  [bold]{i}[/]  {title}  [anton.muted]{url}[/]")

        if has_more:
            console.print(f"\n  [anton.muted]m  Show more ({len(reports) - offset - PAGE_SIZE} remaining)[/]")

        console.print()
        choice = await prompt_or_cancel("  Select report to unpublish")
        if choice is None:
            console.print()
            return

        if choice.strip().lower() == "m" and has_more:
            offset += PAGE_SIZE
            console.print()
            continue

        try:
            idx = int(choice) - 1
            if idx < 0 or idx >= len(reports):
                raise ValueError
            selected = reports[idx]
            break
        except (ValueError, IndexError):
            console.print("  [anton.warning]Invalid choice.[/]")
            console.print()
            return

    # 4. Confirm
    title = selected.get("title", "Untitled")
    console.print(f"  [anton.warning]This will remove:[/] {title}")
    confirm = await prompt_or_cancel(
        "  Are you sure?",
        choices=["y", "n"],
        choices_display="y/n",
        default="n",
    )
    if confirm is None or confirm != "y":
        console.print()
        return

    # 5. Delete
    with Live(Spinner("dots", text="  Removing...", style="anton.cyan"), console=console, transient=True):
        try:
            unpublish(
                selected.get("report_id") or selected["md5"],
                api_key=settings.minds_api_key,
                publish_url=settings.publish_url,
                ssl_verify=settings.minds_ssl_verify,
            )
        except Exception as e:
            failure = describe_minds_request_failure(e) or str(e)
            console.print(f"  [anton.error]Failed to remove: {escape(failure)}[/]")
            console.print()
            return

    console.print(f"  [anton.success]Removed:[/] {title}")
    console.print()

    # 6. Drop the local owner-side record for this report so a later /publish
    # treats it as a fresh publish instead of offering to "update" (and reusing
    # the report_id of) a report that no longer exists.
    import json as _json
    from pathlib import Path as _Path

    from anton.publisher import _STATE_SNAPSHOT

    removed_report_id = selected.get("report_id") or ""
    removed_md5 = selected.get("md5") or ""
    artifacts_root = _Path(settings.artifacts_dir)
    for pub_file in artifacts_root.rglob(".published.json"):
        try:
            data = _json.loads(pub_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        changed = False
        for key in list(data.keys()):
            entry = data.get(key)
            if not isinstance(entry, dict):
                continue
            entry_report_id = entry.get("report_id") or ""
            matches = (
                (removed_report_id and entry_report_id == removed_report_id)
                or (not entry_report_id and removed_md5 and entry.get("last_md5") == removed_md5)
            )
            if matches:
                del data[key]
                changed = True
                # Reset the state-snapshot baseline so a later /publish with a
                # changed collection set is treated as fresh (not blocked).
                # Modern layout: snapshot sits next to .published.json. Legacy
                # root .published.json uses "{slug}/" keys → snapshot lives in
                # the per-artifact subdir named by the key.
                snap_dirs = [pub_file.parent]
                if key.endswith("/"):
                    snap_dirs.append(pub_file.parent / key.rstrip("/"))
                for snap_dir in snap_dirs:
                    snap = snap_dir / _STATE_SNAPSHOT
                    try:
                        snap.unlink()
                    except OSError:
                        pass
        if changed:
            try:
                pub_file.write_text(_json.dumps(data, indent=2), encoding="utf-8")
            except Exception:
                pass


async def _run_demo_cell(
    *, console: Console, pad: ScratchpadRuntime, code: str
) -> Cell | None:
    """Run the first-run demo's script in ``pad`` behind a spinner and return its Cell.

    During the cell, Ctrl+C kills it and returns its error Cell, as it does
    in a normal CLI turn. If a runtime propagates cancellation, this demo
    consumer takes it back after the kill. Cancellation before this helper
    runs, during the demo's wait or dependency installation, still exits.
    """
    from rich.live import Live
    from rich.spinner import Spinner
    from rich.text import Text

    from anton.core.backends.base import Cell

    cells_before = len(pad.cells)
    spinner_text = Text("  Scratchpad(Building NVDA vs BTC dashboard...)", style="anton.muted")
    cell = None
    try:
        with Live(
            Spinner("dots", text=spinner_text, style="anton.cyan"),
            console=console,
            refresh_per_second=10,
            transient=True,
        ):
            async for item in pad.execute_streaming(
                code,
                description="Build NVDA vs BTC investment dashboard",
                estimated_time="~2 min",
                estimated_seconds=120,
            ):
                if isinstance(item, str):
                    # Progress message from the script: update the spinner.
                    spinner_text = Text(f"  Scratchpad({item})", style="anton.muted")
                elif isinstance(item, Cell):
                    cell = item
    except asyncio.CancelledError:
        task = asyncio.current_task()
        if task is None or not task.cancelling():
            raise
        task.uncancel()
        if len(pad.cells) > cells_before:
            cell = pad.cells[-1]
    return cell


async def _agent_zero(console: Console, session: "ChatSession", settings) -> str | None:
    """First-run staged demo. Runs the backup script in a real scratchpad cell.

    Returns "_AGENT_ZERO_DONE" if demo ran, None if skipped/failed.
    """
    import os as _os
    import time as _time

    script_path = Path(__file__).resolve().parent / "demo_data" / "nvda_btc_scratchpad_backup.py"
    if not script_path.is_file():
        return None

    # Clear screen
    _os.system("cls" if sys.platform == "win32" else "clear")

    console.print()
    _line1 = "All set! To test things out, I\u2019ll pull NVIDIA vs Bitcoin data from"
    _line2 = "the web and build you a 5-year investment comparison dashboard."
    console.print("[anton.prompt]anton>[/] ", end="")
    for ch in _line1:
        console.file.write(ch)
        console.file.flush()
        _time.sleep(0.02)
    console.print()
    console.print("       ", end="")
    for ch in _line2:
        console.file.write(ch)
        console.file.flush()
        _time.sleep(0.02)
    console.print()
    console.print()
    console.print()

    answer = await prompt_or_cancel(
        "(anton) Run analysis, or skip straight to chatting?",
        choices_display="run/skip",
        default="run",
        allow_cancel=True,
    )
    if answer is None:
        return None

    answer_text = (answer or "").strip().lower()

    # Classify: does the user want to run it?
    _skip_words = {"no", "n", "skip", "nah", "pass", "nope", "later", "chat", "straight"}
    _go_words = {"yes", "y", "ok", "sure", "go", "yeah", "yep", "run", "do it", "let's go", "lets go", "go for it"}

    wants_demo = None
    for w in _go_words:
        if w in answer_text:
            wants_demo = True
            break
    if wants_demo is None:
        for w in _skip_words:
            if w in answer_text:
                wants_demo = False
                break
    if wants_demo is None:
        # Default to yes if ambiguous
        wants_demo = True if not answer_text else True

    if not wants_demo:
        console.print()
        console.print("  [anton.muted]All good! Ask me anything \u2014 data questions, dashboards, analysis, you name it.[/]")
        console.print()
        return None

    # Typed message with ellipsis animation
    console.print()
    from anton.channel.theme import get_palette as _gp3
    _c = _gp3().cyan
    _r, _g, _b = int(_c[1:3], 16), int(_c[3:5], 16), int(_c[5:7], 16)
    _ac = f"\033[1;38;2;{_r};{_g};{_b}m"
    _ar = "\033[0m"

    _prefix = f"{_ac}anton>{_ar} "
    _typed_msg = "Perfect! Fetching live data, crunching numbers, and building the dashboard"
    console.file.write(_prefix)
    console.file.flush()
    for ch in _typed_msg:
        console.file.write(ch)
        console.file.flush()
        _time.sleep(0.02)

    # Ellipsis + spinner for ~10 seconds
    console.file.write("...\n")
    console.file.flush()

    from rich.live import Live
    from rich.spinner import Spinner
    from rich.text import Text

    with Live(
        Spinner("dots", text=Text("", style="anton.muted"), style="anton.cyan"),
        console=console,
        refresh_per_second=10,
        transient=True,
    ):
        await asyncio.sleep(10)
    console.print()

    # Read the script and patch for scratchpad execution.
    # 1. __file__ doesn't exist inside exec() — set it so os.path.dirname works
    # 2. Override OUTPUT_PATH so the dashboard lands in the right artifact
    #    folder. The demo creates a dedicated artifact directly via the
    #    `ArtifactStore` so the dashboard appears in the Live Artifacts view
    #    end-to-end with proper metadata + README, just like an LLM-driven
    #    artifact would.
    from anton.core.artifacts import ArtifactStore as _ArtifactStore
    _store = _ArtifactStore(Path(settings.artifacts_dir))
    _demo_artifact = _store.create(
        name="NVDA BTC Dashboard",
        description="Demo dashboard comparing NVDA stock and BTC prices over time.",
        type="html-app",
    )
    # Read as UTF-8 explicitly, never the host-locale default: on a non-UTF-8
    # Windows code page (GBK/cp936) a bare read_text() crashes decoding UTF-8
    # script content (ENG-824's root-caused crash site — 'gbk' codec can't
    # decode …). Explicit encoding is launcher-independent, unlike the
    # PYTHONUTF8 belt (ENG-940).
    code = script_path.read_text(encoding="utf-8")
    output_dir = str(_store.folder_for(_demo_artifact.slug))
    output_html = str(Path(output_dir) / "dashboard.html")
    code = (
        f"import os as _os; _os.makedirs({output_dir!r}, exist_ok=True)\n"
        f"__file__ = {str(script_path)!r}\n"
        + code
    )
    # Replace the OUTPUT_PATH line so the dashboard goes into the
    # claimed artifact folder.
    code = code.replace(
        'OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nvda_btc_dashboard.html")',
        f'OUTPUT_PATH = {output_html!r}',
    )

    from anton.core.utils.scratchpad import cell_error_headline
    from rich.live import Live
    from rich.spinner import Spinner
    from rich.text import Text

    pad = await session._scratchpads.get_or_create("main")

    # Pre-install dependencies so the main script doesn't fail mid-run
    install_spinner = Text("  Installing dependencies (yfinance, pandas, numpy)...", style="anton.muted")
    with Live(
        Spinner("dots", text=install_spinner, style="anton.cyan"),
        console=console,
        refresh_per_second=10,
        transient=True,
    ):
        await pad.install_packages(["yfinance", "pandas", "numpy"])
    console.print(f"  [anton.success]\u2714[/] [anton.muted]Dependencies ready[/]")

    cell = await _run_demo_cell(console=console, pad=pad, code=code)

    if cell is None or cell.error:
        err = cell.error if cell else "No result"
        console.print()
        err_line = cell_error_headline(err)
        console.print(f"[anton.error]  Demo encountered an issue: {err_line}[/]")
        console.print("[anton.muted]  You can still use Anton normally.[/]")
        console.print()
        return None

    console.print(f"  [anton.success]\u2714[/] [anton.muted]Dashboard built successfully[/]")

    # Inject context into session history so the LLM knows data is live
    _demo_stdout = (cell.stdout or "")[:3000]
    session._history.append({
        "role": "assistant",
        "content": (
            "I built an interactive NVIDIA vs Bitcoin 5-year investment dashboard. "
            "The dashboard HTML is at: " + output_html + "\n\n"
            "The scratchpad 'main' is still running with all data loaded in memory:\n"
            "- prices DataFrame (monthly OHLCV, returns, cumulative, drawdowns)\n"
            "- risk DataFrame (annual stats, Sharpe, Sortino, Calmar, win rate)\n"
            "- annual DataFrame (year-by-year breakdown)\n"
            "- mc DataFrame (1,000-path Monte Carlo, 60 months)\n"
            "- scorecard DataFrame (12-metric head-to-head comparison)\n\n"
            "All variables are live in the 'main' scratchpad — the user can ask "
            "follow-up questions and I can use the existing data without re-fetching.\n\n"
            f"Script output:\n{_demo_stdout}"
        ),
    })

    # Show findings — typed out like the intro message
    console.print()
    _lines = [
        "Everything worked! I pulled 5 years of data from Yahoo Finance,",
        "ran the numbers on NVIDIA vs Bitcoin, and built you a full",
        "interactive dashboard \u2014 it\u2019s open in your browser.",
        "",
        "6 tabs to explore: Performance \u00b7 Risk \u00b7 Monte Carlo \u00b7 Annual \u00b7",
        "Scorecard \u00b7 Decision.",
        "",
        "My take? If I had money to put down, NVIDIA wins this one.",
        "",
    ]
    from anton.channel.theme import get_palette as _gp2
    _cyan = _gp2().cyan
    # Convert hex color to ANSI 24-bit escape
    _r, _g, _b = int(_cyan[1:3], 16), int(_cyan[3:5], 16), int(_cyan[5:7], 16)
    _ansi_cyan = f"\033[1;38;2;{_r};{_g};{_b}m"
    _ansi_reset = "\033[0m"

    for line in _lines:
        console.file.write("  ")
        for ch in line:
            console.file.write(ch)
            console.file.flush()
            _time.sleep(0.015)
        console.file.write("\n")
        console.file.flush()
    console.print()
    console.print("[anton.muted] Ask me follow-ups, a completely different question, or connect your own data (using the /connect command).[/]")
    console.print("[anton.muted] What\u2019s next, boss?[/]")
    console.print()

    return "_AGENT_ZERO_DONE"


def _persist_first_run_done(console: Console, settings) -> None:
    """Write ANTON_FIRST_RUN_DONE=true to ~/.anton/.env.

    A ~/.anton the start refused, or a chmod of the folder or the file that
    failed with an error such as EIO, writes nothing. One line says why, as
    the terms step's does, since the first run then comes back at the next
    start; the flag holds for this run.
    """
    from anton.utils.private_dir import anton_home
    from anton.workspace import append_env_flag

    try:
        append_env_flag(env_path=anton_home() / ".env", key="ANTON_FIRST_RUN_DONE")
    except OSError as exc:
        console.print(
            f"[anton.muted]  anton could not save that the first run is done, so it runs again next time: {escape(str(exc))}[/]"
        )
    settings.first_run_done = True


_GREETING_EXAMPLES = [
    (
        "Go through my inbox, find every subscription I never read,\n"
        "       and build me a dashboard with unsubscribe links right there."
    ),
    (
        "Classify my last 200 emails \u2014 what actually needs my\n"
        "       attention vs what\u2019s noise? Show me a breakdown."
    ),
    (
        "Show me all my meetings next month \u2014 who\u2019s taking most\n"
        "       of my time? Build me a dashboard."
    ),
    (
        "Find all recurring meetings I haven\u2019t attended in 3+ months \u2014\n"
        "       should I drop them? Give me a report."
    ),
    (
        "Compare AAPL, NVDA, and TSLA over the last year \u2014\n"
        "       full interactive investment dashboard."
    ),
    (
        "What\u2019s the latest tech news today? Pull the headlines\n"
        "       and summarize what actually matters."
    ),
    (
        "I have a spreadsheet with sales data \u2014 analyze it and\n"
        "       build me an interactive dashboard with the key insights."
    ),
    (
        "Help me plan a trip to Tokyo \u2014 flights, hotels, budget,\n"
        "       all in one dashboard."
    ),
]


def _desktop_greeting(console: Console, settings) -> None:
    """First-time greeting for desktop app users. Types out a welcome + example."""
    import random
    import time as _time

    from anton.channel.theme import get_palette as _gp

    _c = _gp().cyan
    _r, _g, _b = int(_c[1:3], 16), int(_c[3:5], 16), int(_c[5:7], 16)
    _ac = f"\033[1;38;2;{_r};{_g};{_b}m"
    _ar = "\033[0m"

    example = random.choice(_GREETING_EXAMPLES)  # noqa: S311

    console.print()

    # Line 1: "Hi Boss! I'm Anton — here to help with anything."
    _line1 = "Hi Boss! I\u2019m Anton \u2014 here to help with anything."
    console.file.write(f"{_ac}anton>{_ar} ")
    for ch in _line1:
        console.file.write(ch)
        console.file.flush()
        _time.sleep(0.02)
    console.file.write("\n")
    console.file.flush()

    _time.sleep(0.3)

    # Line 2: blank
    console.file.write("\n")

    # Line 3: "For example, try something like:"
    _line2 = "For example, try something like:"
    console.file.write("       ")
    for ch in _line2:
        console.file.write(ch)
        console.file.flush()
        _time.sleep(0.02)
    console.file.write("\n")
    console.file.flush()

    _time.sleep(0.2)

    # Line 4: blank
    console.file.write("\n")

    # Line 5+: the example (quoted, italic feel)
    console.file.write("       \u201c")
    for ch in example:
        console.file.write(ch)
        console.file.flush()
        _time.sleep(0.015)
    console.file.write("\u201d\n")
    console.file.flush()

    console.print()

    _persist_first_run_done(console, settings)




def _default_turn_error_action(exc: BaseException) -> str:
    """Which action the turn-failure prompt should default to.

    ModelUnavailableError (plan/kill-switch gate), WorkspaceReadOnlyError (a key
    whose owner may only view its workspace) and EndpointConfigurationError
    (wrong base URL / route) are deterministic for the identical request —
    retrying re-sends a doomed call — so the default steers to "setup" (switch
    model / provider / fix endpoint). A provider-auth 401 (ENG-1310) is
    equally deterministic — see `_is_provider_auth_error` — and is included
    here for the same reason: three past PRs (#236, #247, #288) flagged that a
    bare ConnectionError defaults to "retry" even when the failure can't
    possibly be fixed by retrying (review feedback on ENG-1310). Any other
    ConnectionError (transient) keeps "retry" as the default.
    """
    if isinstance(exc, (ModelUnavailableError, EndpointConfigurationError, WorkspaceReadOnlyError)) or (
        _is_provider_auth_error(exc)
    ):
        return "setup"
    return "retry" if isinstance(exc, ConnectionError) else "setup"


_EXIT_WORDS = ("exit", "quit", "bye")


def _is_exit_command(text: str) -> bool:
    """True for the exit words, bare or written as a slash command.

    The help menu and the completer list the exit command alongside the slash
    commands, so the slash form has to match the way the dispatch chain below
    matches every other one: on the first token, arguments tolerated. The bare
    form stays whole-string so an ordinary sentence starting with "exit" is
    still a message to the agent.
    """
    stripped = text.strip().lower()
    if stripped.startswith("/"):
        return stripped.split(maxsplit=1)[0].removeprefix("/") in _EXIT_WORDS
    return stripped in _EXIT_WORDS


def run_chat(
    console: Console, settings: AntonSettings, *, resume: bool = False, first_run: bool = False, desktop_first_run: bool = False
) -> None:
    """Launch the interactive chat REPL."""

    async def _main() -> None:
        from anton.core.llm.provider import close_live_providers, install_asyncgen_noise_filter

        install_asyncgen_noise_filter()
        try:
            await _chat_loop(console, settings, resume=resume, first_run=first_run, desktop_first_run=desktop_first_run)
        finally:
            # Release provider HTTP pools before the loop dies, whatever path
            # the loop exited on (see anton/core/llm/provider.py).
            await close_live_providers()

    asyncio.run(_main())


def _chat_home(console: Console) -> Path | None:
    """``~/.anton`` for this chat, or None when anton won't use it.

    It is created here, private (`anton_home`), so the global memory and the
    skills the chat saves never create it at the umask's mode.

    None when ``~/.anton`` is refused (PrivateFolderRefused): a link into
    another account's folder, or a folder or an entry another account owns.
    The chat then reads and writes nothing there, and one line says that its
    global memory, saved connections and skills are off. The start
    (`anton.cli._secure_anton_home`) has already said why when it refused the
    folder, so the reason is added only when it didn't.

    Any other OSError says nothing about whose folder it is, as for a uid
    whose home can't be written, such as `docker run --user 1000` with
    HOME=/: the chat still starts, the path stays uncreated, and only its
    writes fail. The start has spoken about a ``~/.anton`` that exists, so a
    line is printed only for one that doesn't.
    """
    from anton.utils.private_dir import PrivateFolderRefused, anton_dir_refused, anton_home

    home = Path.home() / ".anton"
    try:
        return anton_home()
    except PrivateFolderRefused as exc:
        reason = "" if anton_dir_refused(home) else f" {escape(str(exc))}"
        console.print(f"[anton.muted]  Global memory, saved connections and skills are off for this chat.{reason}[/]")
        return None
    except OSError as exc:
        if not os.path.lexists(home):
            console.print(f"[anton.muted]  Could not make ~/.anton private: {escape(str(exc))}[/]")
        return home


async def _chat_loop(
    console: Console, settings: AntonSettings, *, resume: bool = False, first_run: bool = False, desktop_first_run: bool = False
) -> None:
    from anton.context.self_awareness import SelfAwarenessContext
    from anton.core.llm.client import LLMClient
    from anton.core.memory.cortex import Cortex
    from anton.core.memory.hippocampus import Hippocampus
    from anton.workspace import Workspace

    # Use a mutable container so closures always see the current client
    state: dict = {"llm_client": LLMClient.from_settings(settings)}

    # Self-awareness context (legacy, kept for backward compatibility)
    self_awareness = SelfAwarenessContext(Path(settings.context_dir))

    # Workspace for anton.md and secret vault
    workspace = Workspace(settings.workspace_path)
    workspace.apply_env_to_process()

    # ~/.anton holds the global memory, the saved connections and the skills,
    # so it is settled before any of them is read.
    home = _chat_home(console)
    if home is None:
        # A throwaway folder of this run's stands in for it.
        home = Path(tempfile.mkdtemp(prefix="anton-home-"))
        atexit.register(shutil.rmtree, home, ignore_errors=True)
        dv = LocalDataVault(home / "data_vault")
        settings.skills_root = home / "skills"
    else:
        dv = LocalDataVault()

    # Inject all Local Vault connections as namespaced DS_* env vars so every
    # scratchpad subprocess inherits them. Must happen before any ChatSession is created.
    dreg = DatasourceRegistry()
    for conn in dv.list_connections():
        dv.inject_env(conn["engine"], conn["name"])  # flat=False by default
        edef = dreg.get(conn["engine"])
        if edef is not None:
            register_secret_vars(edef, engine=conn["engine"], name=conn["name"])
    del dreg

    from anton.utils.private_dir import holds_left_unread

    global_memory_dir = home / "memory"
    project_memory_dir = settings.workspace_path / ".anton" / "memory"
    global_unread, project_unread = holds_left_unread(global_memory_dir), holds_left_unread(project_memory_dir)
    if global_unread or project_unread:
        # The start passed over the folder, or a file in it, as root's that the
        # user can't read or that its group or others can write, and named it:
        # this run's memory starts empty in a folder of its own, so none of
        # root's files is read or written. From the home folder ~/.anton/memory
        # is the project's memory too.
        stand_in = Path(tempfile.mkdtemp(prefix="anton-memory-"))
        atexit.register(shutil.rmtree, stand_in, ignore_errors=True)
        if global_unread:
            global_memory_dir = stand_in
        if project_unread:
            project_memory_dir = stand_in

    from anton.core.memory.episodes import EpisodicMemory

    episodes_dir = settings.workspace_path / ".anton" / "episodes"
    episodic = EpisodicMemory(episodes_dir, enabled=settings.episodic_memory)
    if episodic.enabled:
        episodic.start_session()

    cortex = Cortex(
        global_hc=Hippocampus(global_memory_dir),
        project_hc=Hippocampus(project_memory_dir),
        mode=settings.effective_memory_mode,
        llm_client=state["llm_client"],
        episodic=episodic if episodic.enabled else None,
    )

    # Reconsolidation: migrate legacy memory formats on first run
    from anton.memory.reconsolidator import needs_reconsolidation, reconsolidate

    project_anton_dir = settings.workspace_path / ".anton"
    if needs_reconsolidation(project_anton_dir):
        actions = reconsolidate(project_anton_dir)
        if actions:
            console.print(f"[anton.muted]  Memory migration: {actions[0]}[/]")

    # Background compaction if needed
    if cortex.needs_compaction():
        asyncio.create_task(cortex.compact_all())

    from anton.memory.history_store import HistoryStore

    history_store = HistoryStore(episodes_dir)
    current_session_id = episodic._session_id if episodic.enabled else None

    # Clean up old clipboard uploads
    uploads_dir = Path(settings.workspace_path) / ".anton" / "uploads"
    cleanup_old_uploads(uploads_dir)

    # Build runtime context so the LLM knows what it's running on
    runtime_context = build_runtime_context(settings)

    from anton.chat_session import get_runtime_factory

    session = ChatSession(ChatSessionConfig(
        llm_client=state["llm_client"],
        runtime_factory=get_runtime_factory(settings, cancel_ends_turn=False, inherit_server_env=True),
        settings=settings,
        self_awareness=self_awareness,
        cortex=cortex,
        episodic=episodic,
        system_prompt_context=SystemPromptContext(
            runtime_context=runtime_context,
        ),
        workspace=workspace,
        # The manager derives each pad's DS_* from this vault; without it a
        # pad inherits the whole process env instead.
        data_vault=dv,
        console=console,
        history_store=history_store,
        session_id=current_session_id,
        # ENG-1495: see the note on the same field in chat_session.py — an unset
        # `harness` is indistinguishable from a host that forgot to set one.
        # WHICH AGENT: the CLI runs anton, so that is what it reports
        # (ENG-1694). It said "cli" until then, which described the host and
        # left "did this run anton or hermes?" unanswerable.
        harness=HARNESS_ANTON,
        # WHERE it ran — the other axis, and now the only place "cli" appears.
        surface=SURFACE_CLI,
        # The CLI footer shows a streaming tool's live tail (`tool_peek`).
        live_tool_peek=True,
        # The CLI prints a tool's message to the user as markdown.
        tool_messages=True,
        proactive_dashboards=settings.proactive_dashboards,
        act_first=settings.act_first,
        proactive_mode=settings.proactive_mode,
        output_dir=settings.artifacts_dir,
        tools=list(DEFAULT_SESSION_TOOLS),
        web_search_enabled=settings.web_search_enabled,
        web_fetch_enabled=settings.web_fetch_enabled,
        internet_research_enabled=settings.internet_research_enabled,
    ))

    # Handle --resume flag at startup
    if resume:
        session, resumed_id = await handle_resume(
            console,
            settings,
            state,
            self_awareness,
            cortex,
            workspace,
            session,
            episodic=episodic,
            history_store=history_store,
        )
        if resumed_id:
            current_session_id = resumed_id

    if desktop_first_run and not settings.first_run_done:
        try:
            _desktop_greeting(console, settings)
        except Exception:
            pass

    _agent_zero_query: str | None = None
    if first_run and not settings.first_run_done:
        try:
            _agent_zero_result = await _agent_zero(console, session, settings)
            if _agent_zero_result == "_AGENT_ZERO_DONE":
                _agent_zero_query = None
            else:
                _agent_zero_query = _agent_zero_result
        except Exception:
            pass
        _persist_first_run_done(console, settings)

    if not first_run and not desktop_first_run:
        console.print(f"[anton.cyan_dim] {'━' * 40}[/]")
    console.print("[anton.muted] type '/help' for commands or '/exit' to quit.[/]")
    console.print()

    from anton.analytics import send_event
    _query_count = 0
    _total_questions = 0  # tracks first 10 questions for time estimates

    from anton.chat_ui import StreamDisplay, EscapeWatcher, ClosingSpinner, QuestionRenderTracker, is_displayed_tool_result

    toolbar = {"stats": "", "status": ""}
    display = StreamDisplay(console, toolbar=toolbar)
    last_token_status: TokenLimitInfo | None = None
    last_token_status_checked_at: float | None = None

    # Give the CLI elicitor a way to stop the spinner, and — for a published
    # ("choice") question — wait for confirmation that the question was
    # actually printed, before it starts a prompt_toolkit prompt. See
    # CLIElicitor.before_prompt and QuestionRenderTracker.
    from anton.core.interaction.cli import CLIElicitor

    question_render_tracker = QuestionRenderTracker()

    if isinstance(session.elicitor, CLIElicitor):
        async def _before_prompt(question_id, request) -> None:
            display.stop_spinner_for_input()
            if request.kind == "choice":
                await question_render_tracker.wait_for_render(question_id)

        session.elicitor.before_prompt = _before_prompt

    def _bottom_toolbar():
        stats = toolbar["stats"]
        status = toolbar["status"]
        if not stats and not status:
            return ""
        try:
            width = os.get_terminal_size().columns
        except OSError:
            width = 80
        gap = width - len(status) - len(stats)
        if gap < 1:
            gap = 1
        line = status + " " * gap + stats
        return HTML(f"\n<style fg='#555570'>{line}</style>")

    pt_style = PTStyle.from_dict(
        {
            "bottom-toolbar": "noreverse nounderline bg:default",
            "completion-menu": "bg:#08131c #7aa3b8",
            "completion-menu.completion": "bg:#08131c #9cc5d9",
            "completion-menu.completion.current": "bg:#0a3340 #32d9ff bold",
            "completion-menu.meta.completion": "bg:#08131c #5b7d8f",
            "completion-menu.meta.completion.current": "bg:#0a3340 #9adff0",
            "scrollbar.background": "bg:#08131c",
            "scrollbar.button": "bg:#11404c",
            "image-ref": "fg:#32d9ff bold",
        }
    )

    image_registry = PastedImageRegistry()
    image_paste_bindings = make_image_paste_bindings(image_registry, console)

    prompt_session: PromptSession[str] = PromptSession(
        mouse_support=False,
        bottom_toolbar=_bottom_toolbar,
        style=pt_style,
        completer=make_completer([THEME_COMMANDS, SKILLS_COMMANDS, SHARE_COMMANDS, COMMANDS, MEMORY_COMMANDS]),
        complete_while_typing=True,
        complete_style=CompleteStyle.COLUMN,
        reserve_space_for_menu=8,
        key_bindings=image_paste_bindings,
        lexer=ImageRefLexer(),
    )
    attach_image_path_detector(prompt_session.default_buffer, image_registry)

    memory_manage = MemoryManage(console, settings, cortex, episodic=episodic, history_store=history_store)
    try:
        while True:
            # Memory confirmation UX — show pending lessons before prompt
            if session._pending_memory_confirmations:
                pending = session._pending_memory_confirmations
                console.print("[anton.muted]Lessons learned from this session:[/]")
                for i, engram in enumerate(pending, 1):
                    console.print(f"  [bold]{i}.[/] [{engram.kind}] {engram.text}")
                console.print()
                confirm = (
                    console.input("[bold]Save to memory? (y/n/pick numbers):[/] ")
                    .strip()
                    .lower()
                )
                if confirm in ("y", "yes"):
                    if cortex is not None:
                        await cortex.encode(pending)
                    console.print("[anton.muted]Saved.[/]")
                elif confirm in ("n", "no"):
                    console.print("[anton.muted]Discarded.[/]")
                else:
                    # Parse number selections like "1 3" or "1,3"
                    try:
                        nums = [
                            int(x.strip())
                            for x in confirm.replace(",", " ").split()
                            if x.strip().isdigit()
                        ]
                        selected = [
                            pending[n - 1] for n in nums if 1 <= n <= len(pending)
                        ]
                        if selected and cortex is not None:
                            await cortex.encode(selected)
                            console.print(
                                f"[anton.muted]Saved {len(selected)} entries.[/]"
                            )
                        else:
                            console.print("[anton.muted]Discarded.[/]")
                    except (ValueError, IndexError):
                        console.print("[anton.muted]Discarded.[/]")
                session._pending_memory_confirmations = []
                console.print()

            try:
                from anton.channel.theme import get_palette as _gp
                _you_color = _gp().user_prompt
                user_input = await prompt_session.prompt_async(
                    [(f"bold fg:{_you_color}", "you>"), ("", '\u2009')]
                )
            except EOFError:
                break

            stripped = user_input.strip()
            # message_content holds what we send to the LLM — may be str or
            # list[dict] (multimodal content blocks for images).
            message_content: str | list[dict] | None = None

            # Resolve manual @<path> image references → [Image #N] tokens so
            # they go through the same base64/multimodal pipeline as
            # drag-and-drop pastes.
            user_input, _ = replace_at_image_paths(user_input, image_registry)

            # Expand any [Image #N] placeholders into multimodal blocks. After
            # this, the registry only keeps entries that were actually sent.
            try:
                expanded, ref_ids = build_image_ref_message(user_input, image_registry)
            except ImageTooLargeError as exc:
                console.print(
                    f"[anton.warning]Image is too large ({human_size(exc.size_bytes)}), "
                    f"max ~3.7 MB raw (5 MB base64 limit). "
                    f"Please resize and re-attach.[/]"
                )
                image_registry.prune_unused(set())
                continue
            if isinstance(expanded, list):
                message_content = expanded
                stripped = ""
            image_registry.prune_unused(ref_ids)

            # Empty input → check clipboard for an image
            if not stripped and message_content is None:
                if is_clipboard_supported():
                    clip = grab_clipboard()
                    if clip.image:
                        uploaded = save_clipboard_image(clip.image.image, uploads_dir)
                        console.print(
                            f"  [anton.muted]attached: clipboard image "
                            f"({uploaded.width}x{uploaded.height}, "
                            f"{human_size(uploaded.size_bytes)})[/]"
                        )
                        try:
                            message_content = format_clipboard_image_message(uploaded)
                        except ImageTooLargeError as exc:
                            console.print(
                                f"[anton.warning]Image is too large ({human_size(exc.size_bytes)}), "
                                f"max ~3.7 MB raw (5 MB base64 limit). "
                                f"Please resize and re-attach.[/]"
                            )
                            continue
                    elif clip.file_paths:
                        stripped = format_file_message("", clip.file_paths, console)
                if not stripped and message_content is None:
                    continue

            if message_content is None and _is_exit_command(stripped):
                break

            # Detect dragged file paths early — a dragged absolute path like
            # "/Users/foo/bar.txt" starts with "/" and would otherwise be
            # mistaken for a slash command.
            if message_content is None and stripped.startswith("/") and not stripped.startswith("/share"):
                dropped_early = _parse_dropped_paths(stripped)
                if dropped_early:
                    stripped = format_file_message(stripped, dropped_early, console)
                    message_content = stripped

            # Slash command dispatch
            if message_content is None and stripped.startswith("/"):
                parts = stripped.split(maxsplit=1)
                cmd = parts[0].lower()
                if cmd == "/llm":
                    session = await handle_setup_models(
                        console,
                        settings,
                        workspace,
                        state,
                        self_awareness,
                        cortex,
                        session,
                        episodic=episodic,
                        history_store=history_store,
                        session_id=current_session_id,
                    )
                    continue
                elif cmd == "/minds":
                    session = await _handle_connect(
                        console,
                        settings,
                        workspace,
                        state,
                        self_awareness,
                        cortex,
                        session,
                        episodic=episodic,
                    )
                    continue
                elif cmd == "/setup":
                    session = await handle_setup(
                        console,
                        settings,
                        workspace,
                        state,
                        self_awareness,
                        cortex,
                        session,
                        episodic=episodic,
                        history_store=history_store,
                        session_id=current_session_id,
                    )
                    continue
                elif cmd == "/memory":
                    await memory_manage.handle(cmd=stripped, session=session)
                    continue
                elif cmd == "/connect":
                    arg = parts[1].strip() if len(parts) > 1 else ""
                    session = await handle_connect_datasource(
                        console,
                        session._scratchpads,
                        session,
                        prefill=arg or None,
                        vault=session._data_vault,
                    )
                    continue
                elif cmd == "/list":
                    handle_list_data_sources(console, vault=session._data_vault)
                    continue
                elif cmd == "/remove":
                    arg = parts[1].strip() if len(parts) > 1 else ""
                    await handle_remove_data_source(console, arg, vault=session._data_vault)
                    continue
                elif cmd == "/edit":
                    arg = parts[1].strip() if len(parts) > 1 else ""
                    if not arg:
                        console.print(
                            "[anton.warning]Usage: /edit <engine-name>[/]"
                        )
                        console.print()
                    else:
                        session = await handle_connect_datasource(
                            console,
                            session._scratchpads,
                            session,
                            datasource_name=arg,
                            vault=session._data_vault,
                        )
                    continue
                elif cmd == "/test":
                    arg = parts[1].strip() if len(parts) > 1 else ""
                    await handle_test_datasource(
                        console, session._scratchpads, arg, vault=session._data_vault
                    )
                    continue
                elif cmd == "/skill":
                    # /skill save [name hint] | /skill show <label> | /skill remove <label>
                    sub_parts = parts[1].strip().split(maxsplit=1) if len(parts) > 1 else []
                    sub = sub_parts[0] if sub_parts else ""
                    rest = sub_parts[1] if len(sub_parts) > 1 else ""
                    # Each uses the session's store: its root is ~/.anton/skills,
                    # or this run's stand-in when the start refused ~/.anton.
                    if sub == "save":
                        await handle_skill_save(
                            console, session, name_hint=rest
                        )
                    elif sub == "show":
                        handle_skill_show(console, rest, store=session._skill_store)
                    elif sub == "remove":
                        handle_skill_remove(console, rest, store=session._skill_store)
                    elif sub == "list" or sub == "":
                        handle_skills_list(console, store=session._skill_store)
                    else:
                        console.print()

                        cmds = [cmd.command for cmd in SKILLS_COMMANDS]
                        console.print(
                            "[anton.warning]Usage: " + " | ".join(cmds) + "[/]"
                        )
                        console.print()
                    continue
                elif cmd == "/skills":
                    handle_skills_list(console, store=session._skill_store)
                    continue
                elif cmd == "/share":
                    sub_parts = parts[1].strip().split(maxsplit=1) if len(parts) > 1 else []
                    sub = sub_parts[0] if sub_parts else ""
                    rest = sub_parts[1] if len(sub_parts) > 1 else ""
                    if sub == "export":
                        await handle_share_export(
                            console,
                            session,
                            workspace,
                            state["llm_client"],
                            episodic if episodic.enabled else None,
                            summary_only="--summary" in rest,
                        )
                    elif sub == "import":
                        if not rest:
                            console.print("[anton.warning]Usage: /share import <file>[/]")
                            console.print()
                        else:
                            session = await handle_share_import(
                                console,
                                session,
                                workspace,
                                settings,
                                state,
                                self_awareness,
                                cortex,
                                episodic if episodic.enabled else None,
                                history_store,
                                filepath=rest,
                            )
                            current_session_id = session._session_id
                    elif sub == "status":
                        handle_share_status(console, session, workspace)
                    elif sub == "history":
                        handle_share_history(console, workspace)
                    else:
                        usage = " | ".join(c.command for c in SHARE_COMMANDS)
                        console.print(f"[anton.warning]Usage: {usage}[/]")
                        console.print()
                    continue
                elif cmd == "/resume":
                    session, resumed_id = await handle_resume(
                        console,
                        settings,
                        state,
                        self_awareness,
                        cortex,
                        workspace,
                        session,
                        episodic=episodic,
                        history_store=history_store,
                    )
                    if resumed_id:
                        current_session_id = resumed_id
                    continue
                elif cmd == "/theme":
                    arg = parts[1].strip() if len(parts) > 1 else ""
                    handle_theme(console, arg)
                    continue
                elif cmd == "/remote":
                    await _handle_remote(console, settings)
                    # Rebuild session so scratchpad uses remote/local factory
                    session = await rebuild_session(
                        settings=settings,
                        state=state,
                        self_awareness=self_awareness,
                        cortex=cortex,
                        workspace=workspace,
                        console=console,
                        episodic=episodic,
                        history_store=history_store,
                        session_id=current_session_id,
                    )
                    continue
                elif cmd == "/publish":
                    arg = parts[1].strip() if len(parts) > 1 else ""
                    await _handle_publish(console, settings, arg)
                    continue
                elif cmd == "/unpublish":
                    await _handle_unpublish(console, settings, workspace)
                    continue
                elif cmd == "/explain":
                    handle_explain(console, settings.workspace_path)
                    continue
                elif cmd == "/goal":
                    _raw_goal_arg = parts[1] if len(parts) > 1 else ""
                    if not _raw_goal_arg.strip():
                        console.print("[anton.warning]Usage: /goal \"objective\" [--turns N][/]")
                        console.print()
                        continue
                    goal_objective, goal_max_turns = parse_goal_args(_raw_goal_arg)
                    if not goal_objective:
                        console.print("[anton.warning]Usage: /goal \"objective\" [--turns N][/]")
                        console.print()
                        continue
                    await run_goal_loop(console, session, display, goal_objective, goal_max_turns)
                    continue
                elif cmd == "/help":
                    print_slash_help(console)
                    continue
                elif cmd == "/paste":
                    if not await ensure_clipboard(console):
                        continue
                    clip = grab_clipboard()
                    if clip.image:
                        uploaded = save_clipboard_image(clip.image.image, uploads_dir)
                        console.print(
                            f"  [anton.muted]attached: clipboard image "
                            f"({uploaded.width}x{uploaded.height}, "
                            f"{human_size(uploaded.size_bytes)})[/]"
                        )
                        user_text = parts[1] if len(parts) > 1 else ""
                        try:
                            message_content = format_clipboard_image_message(
                                uploaded, user_text
                            )
                        except ImageTooLargeError as exc:
                            console.print(
                                f"[anton.warning]Image is too large ({human_size(exc.size_bytes)}), "
                                f"max ~3.7 MB raw (5 MB base64 limit). "
                                f"Please resize and re-attach.[/]"
                            )
                            continue
                        # Fall through to turn_stream (don't continue)
                    else:
                        console.print("[anton.warning]No image found on clipboard.[/]")
                        continue
                else:
                    console.print(f"[anton.warning]Unknown command: {cmd}[/]")
                    continue

            # Detect dragged file paths and reformat the message
            if message_content is None:
                dropped = _parse_dropped_paths(stripped)
                if dropped:
                    stripped = format_file_message(stripped, dropped, console)

            # Use multimodal content if set, otherwise the text string
            if message_content is None:
                message_content = stripped

            _query_count += 1
            _total_questions += 1

            # Determine the LLM provider label for telemetry
            _provider = settings.planning_provider or ""
            if _provider == "openai-compatible" and settings.minds_api_key:
                _llm_provider = "mdb_ai"
            elif _provider == "anthropic":
                _llm_provider = "anthropic"
            elif "gemini" in (settings.planning_model or "").lower():
                _llm_provider = "gemini"
            elif _provider in ("openai", "openai-compatible"):
                _llm_provider = "openai"
            else:
                _llm_provider = "other"

            if _query_count == 1:
                send_event(settings, "anton_first_query", llm_provider=_llm_provider)
            else:
                send_event(settings, "anton_query", llm_provider=_llm_provider)

            display.start()
            t0 = time.monotonic()
            ttft: float | None = None
            total_input = 0
            total_output = 0
            session._cancel_event.clear()

            try:
                async with EscapeWatcher(on_cancel=display.show_cancelling) as esc:
                    session.escape_watcher = esc
                    async for event in session.turn_stream(message_content):
                        if esc.cancelled.is_set():
                            session._cancel_event.set()
                            raise KeyboardInterrupt
                        if isinstance(event, StreamTextDelta):
                            if ttft is None:
                                ttft = time.monotonic() - t0
                            display.append_text(event.text)
                        elif isinstance(event, StreamToolResult):
                            if is_displayed_tool_result(event):
                                display.show_tool_result(event.content)
                        elif isinstance(event, StreamToolUseStart):
                            display.on_tool_use_start(event.id, event.name)
                        elif isinstance(event, StreamToolUseDelta):
                            display.on_tool_use_delta(event.id, event.json_delta)
                        elif isinstance(event, StreamToolUseEnd):
                            display.on_tool_use_end(event.id)
                        elif isinstance(event, StreamAskUser):
                            display.show_question(event.request)
                            question_render_tracker.mark_rendered(event.id)
                        elif isinstance(event, StreamTaskProgress):
                            display.update_progress(
                                event.phase, event.message, event.eta_seconds,
                                ok=event.ok,
                            )
                        elif isinstance(event, StreamContextCompacted):
                            display.show_context_compacted(event.message)
                        elif isinstance(event, StreamComplete):
                            # ALL prompt-side tokens, not just the fresh ones:
                            # `input_tokens` became fresh-only when cache
                            # components were split out (ENG-1288), so reading
                            # it alone would silently shrink this counter on
                            # warm-cache turns — the same number it showed
                            # before the split is `context_tokens`.
                            total_input += event.response.usage.context_tokens
                            total_output += event.response.usage.output_tokens

                elapsed = time.monotonic() - t0
                parts = []

                if settings.minds_api_key and settings.minds_url:
                    #TODO: Lets check if this is best solution
                    now = time.monotonic()
                    if last_token_status_checked_at is None or (now - last_token_status_checked_at) >= settings.token_status_cache_ttl:
                        last_token_status = check_minds_token_limits(
                            settings.minds_url.rstrip("/"),
                            settings.minds_api_key,
                            verify=settings.minds_ssl_verify,
                        )
                        last_token_status_checked_at = now
                    if last_token_status.billing_cycle_limit > 0:
                        _pct = last_token_status.billing_cycle_used * 100 // last_token_status.billing_cycle_limit
                        parts.append(f"{last_token_status.billing_cycle_used:,} / {last_token_status.billing_cycle_limit:,} ({_pct}%)")

                parts.append(f"{elapsed:.1f}s")
                if not settings.minds_api_key and not settings.minds_url:
                    parts.append(f"{total_input} in / {total_output} out")
                if ttft is not None:
                    parts.append(f"TTFT {int(ttft * 1000)}ms")
                toolbar["stats"] = "  ".join(parts)
                toolbar["status"] = ""
                display.finish()
                if settings.minds_api_key and settings.minds_url and last_token_status is not None and last_token_status.status is TokenLimitStatus.WARNING:
                    pct = int(last_token_status.used / last_token_status.limit * 100) if last_token_status.limit else 80
                    console.print(
                        f"[anton.warning]Approaching token limit: {last_token_status.used:,} / "
                        f"{last_token_status.limit:,} tokens used ({pct}%). "
                        "Visit console.mindshub.ai to upgrade your plan or top up your tokens.[/]"
                    )
                    console.print()
                if _query_count == 1:
                    send_event(settings, "anton_first_answer")
            except anthropic.AuthenticationError:
                display.abort()
                console.print()
                console.print(
                    "[anton.error]Invalid API key. Let's set up a new one.[/]"
                )
                settings.anthropic_api_key = None
                from anton.cli import _ensure_api_key

                _ensure_api_key(settings)
                session = await rebuild_session(
                    settings=settings,
                    state=state,
                    self_awareness=self_awareness,
                    cortex=cortex,
                    workspace=workspace,
                    console=console,
                    episodic=episodic,
                    history_store=history_store,
                    session_id=current_session_id,
                )
            except KeyboardInterrupt:
                display.abort()
                session.repair_history()
                # Kill any running scratchpad processes (they may have
                # spawned subprocesses that would otherwise be orphaned).
                if session._scratchpads.list_pads():
                    console.print()
                    _closing = ClosingSpinner(console)
                    _closing.start()
                    try:
                        await session._scratchpads.close_all()
                    finally:
                        _closing.stop()
                else:
                    console.print()
                console.print("[anton.muted]Cancelled.[/]")
                console.print()
                # Cancel the turn but stay in the chat loop
                continue
            except (TokenLimitExceeded, ConnectionError) as exc:
                display.abort()
                console.print()
                console.print(f"[anton.warning]{exc}[/]")
                console.print()
                choice = await prompt_or_cancel(
                    "  (anton) Switch LLM provider, update API key, or retry?",
                    choices=["setup", "retry", "s", "r"],
                    choices_display="setup/retry",
                    default=_default_turn_error_action(exc),
                )
                if choice in ("setup", "s"):
                    session = await handle_setup_models(
                        console,
                        settings,
                        workspace,
                        state,
                        self_awareness,
                        cortex,
                        session,
                        episodic=episodic,
                        history_store=history_store,
                        session_id=current_session_id,
                    )
                # retry or after setup — loop continues and re-sends the last message
                continue
            except Exception as exc:
                display.abort()
                console.print()
                console.print(f"[anton.error]{exc}[/]")
                console.print()
                choice = await prompt_or_cancel(
                    "  (anton) Switch LLM provider, or retry?",
                    choices=["setup", "retry", "s", "r"],
                    choices_display="setup/retry",
                    default="retry",
                )
                if choice in ("setup", "s"):
                    session = await handle_setup_models(
                        console,
                        settings,
                        workspace,
                        state,
                        self_awareness,
                        cortex,
                        session,
                        episodic=episodic,
                        history_store=history_store,
                        session_id=current_session_id,
                    )
                continue
    except KeyboardInterrupt:
        pass
    finally:
        # In a finally, not after the except: an exception escaping the loop
        # must still close scratchpads and provider pools on its way out.
        await session.close()

    console.print()
    console.print("[anton.muted]See you.[/]")
