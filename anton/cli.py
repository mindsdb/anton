from __future__ import annotations

import asyncio
import concurrent.futures
import errno
import importlib
import logging
import os
import shutil
import stat
import subprocess
import sys
import webbrowser
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

import typer
from rich.console import Console
from rich.live import Live
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Confirm
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

if TYPE_CHECKING:
    from anton.config.settings import AntonSettings
    from anton.utils.private_dir import PrivateFolderRefused

from anton import __version__
from anton.core.llm.provider import close_live_providers, install_asyncgen_noise_filter

from anton.utils.prompt import prompt_or_cancel
from anton.core.llm.openai import build_chat_completion_kwargs, _is_azure_endpoint
from anton.core.llm.endpoints import ENDPOINT_LOCAL, classify_base_url

from anton.chat import ChatSession
from anton.chat_session import get_runtime_factory
from anton.core.session import ChatSessionConfig
from anton.core.llm.client import LLMClient
from anton.core.backends.manager import ScratchpadManager
from anton.core.datasources.data_vault import LocalDataVault

from anton.commands.datasource import (
    handle_remove_data_source,
    handle_connect_datasource,
    handle_list_data_sources,
    handle_test_datasource
)
from anton.minds_client import minds_v1_base, resolve_and_probe

# The CLI configures no logging, so without a handler on the package logger
# Python's lastResort writes WARNING and above straight to stderr — into the
# middle of the rich Live render. Propagation is untouched, so a host that does
# configure logging (the cowork sidecar, the cloud pod) still emits them.
logging.getLogger("anton").addHandler(logging.NullHandler())


def _run_and_close(coro):
    """Run a coroutine, then release provider HTTP pools before the loop dies."""
    async def _wrapped():
        install_asyncgen_noise_filter()
        try:
            return await coro
        finally:
            await close_live_providers()
    return asyncio.run(_wrapped())


def _build_scratchpad_manager(
    settings,
    llm_client: LLMClient | None = None,
) -> ScratchpadManager:
    llm_client = llm_client or LLMClient.from_settings(settings)
    coding_conn = llm_client.coding_provider.export_connection_info()
    return ScratchpadManager(
        runtime_factory=get_runtime_factory(settings, cancel_ends_turn=False, inherit_server_env=True),
        coding_provider=coding_conn.provider,
        coding_model=llm_client.coding_model,
        coding_api_key=coding_conn.api_key or "",
        coding_base_url=coding_conn.base_url or "",
        coding_flavor=coding_conn.flavor,
        image_model=llm_client.image_model,
        workspace_path=settings.workspace_path,
        # Without a vault the manager cannot derive a pad's DS_* and the pad
        # falls back to inheriting the whole process env.
        data_vault=LocalDataVault(),
    )



def url_hostname(url: str) -> str:
    """Return the lowercased hostname of *url*, or empty string on parse failure."""
    from urllib.parse import urlparse
    try:
        return urlparse(url).hostname or ""
    except Exception:
        return ""


def is_minds_host(base: str, minds_url: str = "") -> bool:
    """Whether *base* points at MindsHub rather than an endpoint of the user's own.

    Judged from the endpoint, never from whether a MindsHub key or URL happens to
    be configured: signing in sets those, so a user running a local model has
    them too. *minds_url* covers self-hosted gateways on a private host.

    A schemeless base ("api.mindshub.ai/v1") names no host to ``urlparse`` and
    so reads as not-MindsHub. Deliberate: this only picks a display label, and
    declining to claim MindsHub is the safe direction. Cowork's equivalent
    assumes a scheme, because there the answer decides routing.
    """
    from urllib.parse import urlparse

    def _origin(url: str) -> tuple[str, int | None]:
        try:
            parsed = urlparse(url)
            return (parsed.hostname or "", parsed.port)
        except Exception:
            return ("", None)

    host, port = _origin(base)
    if not host:
        return False
    # Host AND port: a self-hosted gateway and a local model server often share
    # a machine and differ only by port.
    if minds_url and (host, port) == _origin(minds_url):
        return True
    return host in ("mindshub.ai", "mdb.ai") or host.endswith(
        (".mindshub.ai", ".mdb.ai")
    )


def openai_compatible_label(settings) -> str:
    """Display label for an ``openai-compatible`` provider.

    Names the endpoint that will actually serve requests, read from
    ``openai_base_url``. Not from ``minds_url``: signing in to MindsHub sets
    that, so a user pointed at a local model has it too and would be told their
    prompts go to MindsHub when they do not.

    Shared with the ``/setup`` summary so the two surfaces cannot disagree
    about where requests go.
    """
    base = settings.openai_base_url or ""
    if is_minds_host(base, settings.minds_url or ""):
        return "MindsHub"
    host = url_hostname(base)
    if host == "generativelanguage.googleapis.com" or host.endswith(
        ".generativelanguage.googleapis.com"
    ):
        return "Google Gemini"
    if base:
        return f"OpenAI-compatible ({base})"
    return "OpenAI-compatible"


def _reexec() -> None:
    """Re-execute the current process from scratch using the original binary."""
    # Prefer the installed `anton` binary so the uv tool wrapper re-runs correctly.
    binary = shutil.which("anton") or sys.argv[0]
    os.execv(binary, [binary] + sys.argv[1:])


# Core dependencies from pyproject.toml that anton needs at runtime
_REQUIRED_PACKAGES: dict[str, str] = {
    "anthropic": "anthropic>=1.0",
    "openai": "openai>=3.0",
    "httpx2": "httpx2>=2.7,<3",
    "pydantic": "pydantic>=2.0",
    "pydantic_settings": "pydantic-settings>=2.0",
    "prompt_toolkit": "prompt-toolkit>=3.0",
}
# typer and rich are already imported above — if they were missing we'd
# never reach this point, so no need to check them.


def _check_dependencies() -> list[str]:
    """Return list of missing package install specs."""
    missing: list[str] = []
    for module_name, install_spec in _REQUIRED_PACKAGES.items():
        try:
            importlib.import_module(module_name)
        except ImportError:
            missing.append(install_spec)
    return missing


def _find_uv() -> str | None:
    """Find the uv binary."""
    uv = shutil.which("uv")
    if uv:
        return uv

    if sys.platform == "win32":
        candidates = (
            os.path.expanduser("~/.local/bin/uv.exe"),
            os.path.expanduser("~/.cargo/bin/uv.exe"),
        )
    else:
        candidates = (
            os.path.expanduser("~/.local/bin/uv"),
            os.path.expanduser("~/.cargo/bin/uv"),
        )

    for candidate in candidates:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _ensure_dependencies(console: Console) -> None:
    """Check for missing dependencies and offer to install them."""
    missing = _check_dependencies()
    if not missing:
        return

    console.print()
    console.print("[anton.warning]Missing dependencies detected:[/]")
    for pkg in missing:
        console.print(f"  [bold]- {pkg}[/]")
    console.print()

    # Check if install script is available locally (dev checkout)
    repo_root = Path(__file__).resolve().parent.parent
    if sys.platform == "win32":
        install_script = repo_root / "install.ps1"
    else:
        install_script = repo_root / "install.sh"
    uv = _find_uv()

    if uv:
        if Confirm.ask(
            f"Install missing packages with uv?",
            default=True,
            console=console,
        ):
            console.print(
                f"[anton.muted]  Running: uv pip install {' '.join(missing)}[/]"
            )
            result = subprocess.run(
                [uv, "pip", "install", "--python", sys.executable, *missing],
                capture_output=True,
            )
            if result.returncode == 0:
                console.print("[anton.success]  Dependencies installed.[/]")
                _reexec()
            else:
                console.print(f"[anton.error]  Install failed:[/]")
                console.print(
                    result.stderr.decode() if result.stderr else result.stdout.decode()
                )
                if install_script.is_file():
                    if sys.platform == "win32":
                        console.print(
                            f"\n[anton.muted]  Or run the install script: powershell -File {install_script}[/]"
                        )
                    else:
                        console.print(
                            f"\n[anton.muted]  Or run the install script: sh {install_script}[/]"
                        )
            raise typer.Exit(0)
    elif install_script.is_file():
        console.print(f"To install all dependencies, run:")
        if sys.platform == "win32":
            console.print(f"  [bold]powershell -File {install_script}[/]")
        else:
            console.print(f"  [bold]sh {install_script}[/]")
        console.print()
        raise typer.Exit(1)
    else:
        console.print("To install missing dependencies, run:")
        console.print(f"  [bold]pip install {' '.join(missing)}[/]")
        console.print()
        if sys.platform == "win32":
            console.print(
                "[anton.muted]Or reinstall anton: irm https://raw.githubusercontent.com/mindsdb/anton/main/install.ps1 | iex[/]"
            )
        else:
            console.print(
                '[anton.muted]Or reinstall anton: curl -sSf https://raw.githubusercontent.com/mindsdb/anton/main/install.sh | sh && export PATH="$HOME/.local/bin:$PATH"[/]'
            )
        console.print()
        raise typer.Exit(1)


_TERMS_SUMMARY = (
    "[bold]What you should know[/]\n\n"
    "  • Anton runs on your machine. Your code, files, and queries\n"
    "    stay local unless you explicitly ask Anton to send them.\n\n"
    "  • Anton sends usage events with an installation ID. In Cowork,\n"
    "    signed-in turns also carry your account and organization IDs,\n"
    "    so MindsDB can tie them to your account. Events omit messages\n"
    "    and file contents. Browser events omit page text and visited URLs.\n"
    "    Anton sends datasource and model names as entered, including\n"
    "    any address or file path used as a name. To opt out, export\n"
    "    [anton.cyan]ANTON_ANALYTICS_ENABLED=false[/] in your shell before starting\n"
    "    or restarting Anton.\n\n"
    "  • When Anton uses an LLM provider you configure (OpenAI,\n"
    "    Anthropic, Minds, etc.), the prompts you send go to that\n"
    "    provider and are governed by their own terms.\n\n"
    "  • You're responsible for what Anton does on your behalf —\n"
    "    review proposed actions before authorizing them.\n\n"
    "[bold]Full text[/]\n\n"
    "  Terms:    [link=https://mindsdb.com/terms]https://mindsdb.com/terms[/]\n"
    "  Privacy:  [link=https://mindsdb.com/privacy-policy]https://mindsdb.com/privacy-policy[/]\n"
)


def _render_terms_screen(console: Console) -> None:
    """Render the welcome banner + policy summary panel."""
    os.system("cls" if sys.platform == "win32" else "clear")

    logo = "A N T O N"
    welcome = "Welcome to MindsDB-Anton"
    console.print()
    console.print(Text(logo, style="bold cyan", justify="center"))
    console.print()
    console.print(Text(welcome, style="bold", justify="center"))
    console.print()
    console.print(
        "  Thank you for choosing Anton. Before we start, please review\n"
        "  and accept our Anton policies."
    )
    console.print()
    console.print(
        Panel(
            _TERMS_SUMMARY,
            title="Anton — Terms & Privacy",
            title_align="left",
            border_style="anton.cyan",
            padding=(1, 2),
        )
    )
    console.print()


def _show_full_policies(console: Console) -> None:
    """Render the full Terms + Privacy Policy through the system pager."""
    from rich.markdown import Markdown
    from rich.rule import Rule

    from anton.policies import PRIVACY_POLICY_MD, TERMS_OF_USE_MD

    with console.pager(styles=True):
        console.print(Markdown(TERMS_OF_USE_MD))
        console.print()
        console.print(Rule(style="anton.cyan"))
        console.print()
        console.print(Markdown(PRIVACY_POLICY_MD))


def _ensure_terms_consent(console: Console, settings) -> None:
    """Show terms acceptance screen on first run and persist the choice."""
    from rich.prompt import Prompt

    accepted: bool | None = None
    while accepted is None:
        _render_terms_screen(console)
        choice = Prompt.ask(
            "  Accept Terms and Privacy Policy? "
            "[bold]y[/]es / [bold]n[/]o / [bold]s[/]how full text",
            choices=["y", "n", "s"],
            default="y",
            show_choices=False,
            console=console,
        ).lower()

        if choice == "y":
            accepted = True
        elif choice == "n":
            accepted = False
        elif choice == "s":
            _show_full_policies(console)

    if not accepted:
        console.print()
        console.print("  [anton.warning]You must accept the policies to use Anton.[/]")
        raise typer.Exit(0)

    # Persist consent to ~/.anton/.env
    from anton.utils.private_dir import anton_home
    from anton.workspace import append_env_flag

    try:
        append_env_flag(env_path=anton_home() / ".env", key="ANTON_TERMS_CONSENT")
    except OSError as exc:
        # A ~/.anton the start refused is never written, and neither is one
        # whose chmod failed with an error such as EIO; the answer holds for
        # this run.
        console.print(f"[anton.muted]  Your answer was not saved: {escape(str(exc))}[/]")

    settings.terms_consent = True

    # Clear screen so onboarding starts fresh
    os.system("cls" if sys.platform == "win32" else "clear")


app = typer.Typer(
    name="anton",
    help="Anton — a self-evolving autonomous system",
)


def _make_console() -> Console:
    from anton.channel.theme import build_rich_theme, detect_color_mode

    mode = detect_color_mode()
    return Console(theme=build_rich_theme(mode))


console = _make_console()
_ensure_dependencies(console)

import openai
from openai import AzureOpenAI


def _get_settings(ctx: typer.Context):
    """Retrieve the resolved AntonSettings from context."""
    return ctx.obj["settings"]


def _ensure_vault_gitignored(anton_dir: Path) -> bool:
    """Make sure `.anton/.env*` is ignored by git. True if it now is.

    Scoped to `.env*`, NOT `*`: `.anton/` is the workspace state directory, so
    ignoring all of it would silently drop `anton.md`, `memory/`, `episodes/`
    and every published dashboard under `artifacts/` out of `git add -A` —
    invisibly, because already-tracked files keep working.

    Appends when a `.gitignore` already exists rather than skipping: a project
    that happens to have one would otherwise get no protection at all.
    """
    from anton.utils.gitignore import ensure_gitignored

    try:
        ensure_gitignored(folder=anton_dir, pattern=".env*")
        return True
    except OSError:
        return False


def _reconcile_publish_identity(settings) -> bool:
    """Collapse a legacy project-vault MindsHub key into the global vault.

    The CLI has ONE publish identity, in ``~/.anton/.env`` (ENG-1424). Before
    that decision, ``/publish`` persisted the key into ``<project>/.anton/.env``
    on every success, so machines in the wild carry a copy in every project
    folder ever published from. Those copies matter even though nothing writes
    them any more, because ``_ensure_workspace`` below promotes the project
    vault into ``os.environ`` — above every config file — where the stale key
    still reaches the scratchpad subprocess (``core/backends/scratchpad_boot``),
    the ``ANTON_MINDS_API_KEY`` → ``OPENAI_API_KEY`` fallback in
    ``core/backends/local``, and any mid-turn settings rebuild. Simply removing
    the writer left them promoted forever, where the old code at least rewrote
    them with the live key on each publish.

    So reconcile once, at boot, before any promotion — but NEVER destroy a
    credential to do it. We cannot tell which of two keys authenticates:
    reading a vault is a presence check, exactly the ``_has_api_key`` weakness
    this ticket documents elsewhere, and assuming the global one is current
    gets it backwards on the machine state the ticket actually measured (a
    valid project key alongside an invalid 7-character global one). Three
    cases, none lossy:

    * global vault empty → move the project key up. This is also what makes
      ``anton --folder <dir>`` work: ``_build_env_files`` is evaluated at
      import time against ``Path.cwd()``, so a ``-f`` target's vault is not in
      the settings chain at all and its key would otherwise be invisible.
    * the two are the same string → the project copy is redundant; drop it.
    * they differ → keep the global one (one identity is the point), but
      archive the project's to ``.anton/.env.superseded`` first, so a user
      whose working key was the project one can get it back with ``cat``.

    Returns True when the on-disk state changed, so the caller re-resolves
    settings (the migrated key only enters the chain via ``~/.anton/.env``).
    """
    from datetime import datetime

    # Reuse the vault's own atomic 0600 writer rather than re-implementing it:
    # the archive holds the same secret as the file it came from, and a plain
    # write_text would leave it at umask mode until a chmod landed.
    from anton.utils.private_dir import write_private_text
    from anton.workspace import Workspace, vault_key

    project_path = Path(settings.workspace_path)
    # resolve() both sides: `workspace_path` is already canonical (Path.cwd() /
    # Path(folder).resolve()) while Path.home() is $HOME verbatim, so on a
    # symlinked home (/home -> /export/home) a lexical == misses. It then treats
    # ONE file as two vaults, finds them trivially "identical", and deletes the
    # user's only key down the duplicate branch.
    if project_path.resolve() == Path.home().resolve():
        return False  # same file — nothing to reconcile

    # A .anton the start refused (`_secure_anton_home`, `_secure_project_anton`)
    # lends no key to compare and takes none: its .env may be another
    # account's, and the move below writes into it.
    from anton.utils.private_dir import anton_dir_refused

    if anton_dir_refused(Path.home() / ".anton") or anton_dir_refused(project_path / ".anton"):
        return False

    # Read both vaults with the parser that resolved the settings, not
    # `get_secret`'s whitespace-only strip. The two disagree on any hand-edited
    # line — `KEY="abc"` reads as `"abc"` one way and `abc` the other — which
    # made two identical keys compare unequal, archiving and "superseding" a
    # key that was never superseded.
    project_ws = Workspace(project_path, settings=settings)
    project_key = vault_key(project_ws.env_path)
    if not project_key:
        return False

    project_ws.make_anton_dir_private()
    global_ws = Workspace(Path.home(), settings=settings)
    global_key = vault_key(global_ws.env_path)

    # Any branch that tells the user which file publishing now uses has to
    # account for ~/.cowork/.env, which sits AFTER ~/.anton/.env in the chain
    # and silently outranks whatever we do here.
    # `~/.cowork/.env` sits AFTER `~/.anton/.env` in the chain, so on a
    # desktop-configured machine it outranks anything reconciliation does here.
    #
    # Two different things are needed from that fact, and conflating them is
    # what this comment exists to prevent:
    #
    #   `publishes_from` — the SOURCE that will actually be used, which is not
    #       always a file: an exported `ANTON_MINDS_API_KEY` outranks all of
    #       them. A message that states the active identity must name THIS,
    #       never `~/.anton/.env` by assumption.
    #   `outranked`      — the explanation, appended to a message whose own
    #       sentence is about a FILE OPERATION ("moved X to Y") and so stays
    #       true regardless of precedence.
    #
    # Appending `outranked` to a sentence that already asserts the active
    # identity produces a message that contradicts itself — "Publishing now
    # uses ~/.anton/.env" immediately followed by "publishing still uses that
    # one" about a different file. ENG-1424 exists because nobody could tell
    # which account publishes; answering that twice, differently, is the same
    # defect in a new place.
    # Read BEFORE `publishes_from` is decided, not just for the `finally`
    # below: `os.environ` outranks every env_file in pydantic-settings, so an
    # exported key is what the session resolves no matter what any file holds.
    # Choosing between the two FILES and calling the winner "what publishes"
    # was wrong for `ANTON_MINDS_API_KEY=X anton` — measured: the message said
    # ~/.cowork/.env while the session resolved X (#458 self-review).
    exported = os.environ.get("ANTON_MINDS_API_KEY")
    cowork_key = vault_key(Path.home() / ".cowork" / ".env")
    #
    # `is not None`, not truthiness: `os.environ` outranks every env_file and
    # `""` is a VALUE there, so an exported-but-empty key wins the resolution
    # while reading as absent. Measured — export empty, and the session
    # resolves `""` from the environment while this said `~/.cowork/.env`
    # (#458 review). The `finally` below already discriminates on `is None`
    # for exactly this reason; these two now agree.
    publishes_from = (
        "the ANTON_MINDS_API_KEY set in your environment"
        if exported is not None
        else "~/.cowork/.env"
        if cowork_key
        else "~/.anton/.env"
    )
    outranked = (
        "\n  (~/.cowork/.env also has a key and takes precedence,"
        "\n   so publishing still uses that one.)"
        if cowork_key
        else ""
    )

    # This is a DISK migration; the process environment is not ours to edit.
    # `set_secret`/`remove_secret` both write os.environ as a side effect
    # (workspace.py), so an operator running `ANTON_MINDS_API_KEY=X anton` would
    # have X silently popped here — and pydantic ranks os.environ above every
    # env_file, so X is exactly the key that session was resolving. Snapshot and
    # restore around the whole migration.

    try:
        if not global_key:
            global_ws.set_secret("ANTON_MINDS_API_KEY", project_key)
            project_ws.remove_secret("ANTON_MINDS_API_KEY")
            message = (
                "  Moved this project's saved publish key to ~/.anton/.env" + outranked
            )
        elif global_key == project_key:
            project_ws.remove_secret("ANTON_MINDS_API_KEY")
            message = "  Removed a duplicate publish key from this project (same key as ~/.anton/.env)"
        else:
            # Do not write the archive unless it is certain to be ignored by
            # git: the whole point is to keep a live credential out of a commit,
            # so failing to protect it and writing it anyway is worse than not
            # archiving at all. Leaving the key in .anton/.env costs nothing —
            # the machine stays exactly as it was.
            if not _ensure_vault_gitignored(project_ws.env_path.parent):
                console.print(
                    "[anton.muted]  Left this project's publish key in place: could not"
                    " write .anton/.gitignore to keep the archive out of git.[/]"
                )
                return False

            archive = project_ws.env_path.with_name(".env.superseded")
            previous = archive.read_text(encoding="utf-8") if archive.is_file() else ""
            write_private_text(
                archive,
                f"{previous}# superseded {datetime.now():%Y-%m-%d %H:%M}, was in .anton/.env\n"
                f"ANTON_MINDS_API_KEY={project_key}\n",
            )
            project_ws.remove_secret("ANTON_MINDS_API_KEY")
            # Names `publishes_from`, not `~/.anton/.env`, and carries no
            # `outranked` suffix: this sentence IS the active-identity claim,
            # so it has to be true on its own rather than corrected below it.
            message = (
                "  This project had a different publish key than ~/.anton/.env.\n"
                f"  Publishing now uses {publishes_from}; the project's key was saved to\n"
                f"  {escape(str(archive))} in case it was the one you wanted."
            )
    finally:
        # In `finally`, not after the branches: `main` catches OSError and boots
        # on, so a write failing midway would otherwise leave the operator's
        # exported key replaced for the whole session and every scratchpad child,
        # with no re-resolve to correct it.
        if exported is None:
            os.environ.pop("ANTON_MINDS_API_KEY", None)
        else:
            os.environ["ANTON_MINDS_API_KEY"] = exported

    # The .env chain is built ONCE at import from the files that existed then
    # (config/settings.py). Creating ~/.anton/.env a moment ago does not add it,
    # so the caller's re-resolve would read a chain that no longer describes the
    # disk and come back with no key at all — right after we told the user we
    # had moved theirs there. Refresh in place: other modules import this list
    # object, so rebinding the module global would not reach them.
    from anton.config.settings import _ENV_FILES, _build_env_files

    _ENV_FILES[:] = _build_env_files()

    # Say so. This can change which account publishes (that is the point of
    # collapsing to one identity), and a silent identity change is the exact
    # failure ENG-1424 is about. The wording must not claim the retained key is
    # the good one — nothing here has authenticated either of them.
    console.print(f"[anton.muted]{message}[/]")
    return True


def _secure_anton_home() -> bool:
    """Tighten an existing ~/.anton to 0700 and its .env to 0600 before anything reads them.

    An earlier version left both at the umask's modes, such as 0755 and 0644.
    Nothing is created here: each step that writes into ~/.anton creates it
    0700. A symbolic link at ~/.anton is followed to a folder this user owns,
    which is tightened with the .env inside it. `protect_anton_dir` also
    checks the entries an earlier run left there, and, once, every entry
    under it, giving each file of the user's with a second name a single name.

    Returns False when ~/.anton was refused, such as a link into another
    account's folder or an entry another account owns, after printing one
    line that says why; its .env must then not be read. Never fatal, for the
    reason given at its call site: an OSError here would stop every `anton`
    command on a container with no writable home.
    """
    from anton.utils.private_dir import tighten_private_file

    home = Path.home() / ".anton"
    try:
        if not home.is_dir():
            return True
        made_private = _open_anton_dir(base=Path.home(), shown="~/.anton")
    except OSError as exc:
        console.print(f"[anton.muted]  Could not make ~/.anton private: {escape(str(exc))}[/]")
        return False
    if not made_private:
        # Its modes can't change, so neither can its files'.
        return True
    try:
        tighten_private_file(path=home / ".env")
    except OSError as exc:
        console.print(f"[anton.muted]  Could not make ~/.anton private: {escape(str(exc))}[/]")
    return True


def _secure_project_anton(*, folder: Path) -> bool:
    """Protect an existing ``folder/.anton`` before `AntonSettings` reads its .env.

    The settings read ``<cwd>/.anton/.env`` for every command, so a folder
    another account owns, or one with a ``.env`` another account planted,
    must be refused before that read. Returns False, after printing why, when
    it was refused. Nothing is created here.
    """
    from anton.workspace import is_home_folder

    if not os.path.lexists(folder / ".anton") or is_home_folder(folder=folder):
        # ~/.anton is _secure_anton_home's.
        return True
    try:
        _open_anton_dir(base=folder, shown=str(folder / ".anton"))
    except OSError as exc:
        console.print(f"[anton.muted]  Did not load {escape(str(folder / '.anton' / '.env'))}: {escape(str(exc))}[/]")
        return False
    return True


#: The folders `_open_anton_dir` has already said it left as they are.
_LEFT_AS_THEY_ARE: set[str] = set()


def _open_anton_dir(*, base: Path, shown: str) -> bool:
    """Make ``base/.anton`` private (`protect_anton_dir`) before anything reads it.

    Returns True when it is private. A refusal, such as a folder or an entry
    another account owns, raises PrivateFolderRefused. A folder that
    `protect_anton_dir` couldn't finish for another reason is used as it is
    only where refusing it would protect nothing (`_used_as_it_is`), such as
    one on a read-only filesystem. It is then used with one line saying so,
    once `check_anton_entries` passes without changing anything, and this
    returns False. A file with a second name stays as it is then. Otherwise
    the error is raised, as are those checks' refusals.
    """
    from anton.workspace import check_anton_entries, protect_anton_dir

    try:
        protect_anton_dir(base=base)
    except OSError as exc:
        if not _used_as_it_is(exc=exc, anton_dir=base / ".anton"):
            raise
        key = os.path.normcase(os.path.realpath(base / ".anton"))
        if key not in _LEFT_AS_THEY_ARE:
            _LEFT_AS_THEY_ARE.add(key)
            console.print(
                f"[anton.muted]  Could not make {escape(shown)} private, so it stays as it is: {escape(str(exc))}[/]"
            )
        check_anton_entries(base=base, cut_names=False)
        return False
    return True


def _used_as_it_is(*, exc: OSError, anton_dir: Path) -> bool:
    """Whether a ``.anton`` that `protect_anton_dir` couldn't finish is used as it is.

    Only where refusing it would protect nothing: on a read-only filesystem
    (EROFS), where no one can write the folder, and for a folder whose mode
    is still not 0700 after the attempt, whose files any account that can
    list it reads anyway. A refusal never is, such as a folder or an entry
    another account owns. Nor is a file anton couldn't give a single name
    (`SecondNameKept`) in a folder that is now private: its other name would
    see every later write. A Windows folder has no mode to read, so a failed
    cut is refused there too, and any other error leaves the folder as it is
    only while its list is still open to other accounts
    (`windows_list_left_open`): an error raised once the owner-only list is
    in place, or when the list or the user's account can't be read, refuses
    it. The list read is that of the folder a linked ``~/.anton`` leads to,
    which is the folder that got the list, as ``os.stat`` reads a POSIX
    folder's mode past the link.
    """
    from anton.utils import private_dir
    from anton.utils.private_dir import PRIVATE_DIR_MODE, PrivateFolderRefused, SecondNameKept, windows_list_left_open

    cut_failed = isinstance(exc, SecondNameKept)
    if isinstance(exc, PrivateFolderRefused) and not cut_failed:
        return False
    if exc.errno == errno.EROFS:
        return True
    # The flag private_dir's Windows rules follow, so both take the same branch.
    if private_dir._IS_WINDOWS:
        return not cut_failed and windows_list_left_open(path=Path(os.path.realpath(anton_dir)))
    try:
        return stat.S_IMODE(os.stat(anton_dir).st_mode) != PRIVATE_DIR_MODE
    except OSError:
        return False


def _ensure_workspace(settings) -> None:
    """Check workspace state and initialize if needed.

    Boot logic:
    1. If $PWD/.anton exists → use it (local project), boot straight away
    2. If $HOME/.anton exists → use it (global project), boot straight away
    3. Neither exists → create local $PWD/.anton and boot

    A project ``.anton`` anton refuses, such as one with an entry another
    account owns, ends the command with a message (`_exit_refused_project`).
    """
    from anton.utils.private_dir import PrivateFolderRefused
    from anton.workspace import Workspace

    local_path = settings.workspace_path
    global_path = Path.home()

    local_ws = Workspace(local_path)
    global_ws = Workspace(global_path)

    # Always ensure local .anton exists so project memory has a home
    try:
        if not local_ws.is_initialized():
            local_ws.initialize(private=True)
            console.print(f"[anton.muted]  workspace is {local_path}/.anton[/]")
        else:
            # An earlier version left an existing .anton at the umask's mode. A
            # refusal stops the command here, before anything reads the folder.
            _open_anton_dir(base=local_path, shown=str(local_path / ".anton"))
    except PrivateFolderRefused as exc:
        _exit_refused_project(anton_dir=local_path / ".anton", exc=exc)

    # Local env wins, then global fills in anything missing (API keys, etc.)
    # A ~/.anton the start refused (_secure_anton_home) lends nothing.
    from anton.utils.private_dir import anton_dir_refused

    local_ws.apply_env_to_process()
    if local_path != global_path and global_ws.is_initialized() and not anton_dir_refused(global_path / ".anton"):
        global_ws.apply_env_to_process()


def _exit_refused_project(*, anton_dir: Path, exc: PrivateFolderRefused) -> NoReturn:
    """Say why anton won't use the project's ``anton_dir`` and what to do instead, then end the command with exit code 1.

    The command stops rather than going on without the folder: the chat
    would write the project's memory, episodes and uploads into it. The
    reason is the refusal's own message, which says what to do with the
    folder. When the start already refused the folder and printed that
    reason (`_secure_project_anton`, `_secure_anton_home`), it isn't
    repeated.
    """
    from anton.utils.private_dir import anton_dir_refused

    shown = escape(str(anton_dir))
    if anton_dir_refused(anton_dir):
        console.print(f"[anton.error]  anton won't use {shown}, for the reason above.[/]")
    else:
        console.print(f"[anton.error]  anton won't use {shown}: {escape(exc.strerror or str(exc))}.[/]")
    console.print("[anton.muted]  To work somewhere else, run anton from another folder, or pass --folder <path>.[/]")
    raise typer.Exit(1)


def _private_startup_settings(*, folder: str | None) -> AntonSettings:
    from anton.config.settings import AntonSettings, leave_out_env_files_not_own, refuse_anton_dir_env
    from anton.utils.private_dir import CheckUnfinished, is_anton_dir, set_private_home

    # The terminal app keeps the user's data private; the writers that only
    # add to ~/.anton follow this.
    set_private_home(enabled=True)
    # These run before AntonSettings reads ~/.anton/.env, <cwd>/.anton/.env,
    # ~/.cowork/.env and <cwd>/.env, and a folder or file one refuses keeps
    # its .env out of every read. A refused ~/.anton is refused for every
    # later use too (`anton_home`).
    if not _secure_anton_home():
        refuse_anton_dir_env(Path.home() / ".anton")
    if not _secure_project_anton(folder=Path.cwd()):
        refuse_anton_dir_env(Path.cwd() / ".anton")
    # The settings read the working folder's own .env too. Inside a project's
    # .anton, that is a file of the .anton, so each .anton the working folder
    # is or sits in gets the check a start from its project gives it. Windows
    # compares the name without case, and on Linux the name alone decides, so
    # no .anton beside these folders, which the start's gate doesn't check,
    # is looked up (`is_anton_dir`).
    for anton_dir in (folder for folder in (Path.cwd(), *Path.cwd().parents) if is_anton_dir(folder)):
        if not _secure_project_anton(folder=anton_dir.parent):
            refuse_anton_dir_env(anton_dir)
    for left_out in leave_out_env_files_not_own():
        shown = escape(str(left_out.path))
        if isinstance(left_out.cause, CheckUnfinished):
            # Not refused: the settings read below checks it again.
            reason = escape(left_out.cause.reason)
            console.print(
                f"[anton.muted]  Could not finish checking {shown} ({reason}), "
                "so anton checks it again before it loads it.[/]"
            )
        else:
            console.print(f"[anton.muted]  Did not load {shown}: {escape(str(left_out.cause))}[/]")
    _say_what_root_left()
    settings = AntonSettings()
    settings.resolve_workspace(folder)
    # `--folder` names a project the checks above didn't reach. Its .anton is
    # checked the same way before the publish-key step below reads its .env.
    project = settings.workspace_path
    if os.path.realpath(project) != os.path.realpath(Path.cwd()) and not _secure_project_anton(folder=project):
        refuse_anton_dir_env(project / ".anton")
    return settings


#: How many entries of root's `_say_what_root_left` names before it counts the rest.
_ROOT_ENTRIES_NAMED = 5


def _say_what_root_left() -> None:
    """Name, in one line, the entries of root's, and the links of an administrator's, that the checks of ``~/.anton`` left as they are, and how to make them the user's.

    Running anton with sudo can leave them (`anton.utils.private_dir.root_leftovers`).
    anton passes over the ones the user can't read and the ones another
    account could have written, such as root's file that its group or others
    can write, and can't save into a folder of root's, so the line gives the
    command that fixes both
    (`anton.utils.private_dir.CHOWN_COMMAND`), whose trailing slash makes
    chown follow a ``~/.anton`` that is the user's link. Once the user owns
    a file another account could have written, anton reads it like any
    other, so the line asks the user to check those first. The command also
    makes the user's each link of root's or an administrator's that the
    check of the entries anton reads took and that leads outside
    ``~/.anton`` to an entry that is not the user's
    (`anton.utils.private_dir.roots_links_out`), and the check takes the
    user's own link only to the user's own entry, so the line names those
    links and says to delete or replace them first, with sudo where root
    owns the folder that holds one, since the user can't remove an entry
    from a folder of root's. Nothing is said for a
    ``~/.anton`` the start refused, which has its own line.
    """
    from anton.utils.private_dir import CHOWN_COMMAND, anton_dir_refused, root_leftovers, roots_links_out

    leftovers = root_leftovers()
    if not leftovers or anton_dir_refused(Path.home() / ".anton"):
        return
    names = ", ".join(leftover.shown for leftover in leftovers[:_ROOT_ENTRIES_NAMED])
    if len(leftovers) > _ROOT_ENTRIES_NAMED:
        names += f" and {len(leftovers) - _ROOT_ENTRIES_NAMED} more"
    links = roots_links_out()
    before = ""
    if links:
        shown_links = ", ".join(links[:_ROOT_ENTRIES_NAMED])
        if len(links) > _ROOT_ENTRIES_NAMED:
            shown_links += f" and {len(links) - _ROOT_ENTRIES_NAMED} more"
        before = (
            f"The command also makes these links of root's or an administrator's yours: {shown_links}. They lead "
            "outside ~/.anton to entries that aren't yours, and anton won't use ~/.anton with a link of yours "
            "that does, so delete or replace them first, with sudo where root owns the folder that holds one. "
        )
    console.print(
        f"[anton.muted]  These entries in ~/.anton belong to root or an administrator, as running anton with sudo can "
        f"leave them: "
        f"{escape(names)}. anton skips the ones you can't read and the ones another account could have written, "
        f"and it can't save into a folder of root's. Check what the ones another account could have written hold "
        f"before you make them yours, since anton reads them once they are. {escape(before)}To make them yours, run: "
        f"{escape(CHOWN_COMMAND)}[/]"
    )


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    folder: str | None = typer.Option(
        None, "--folder", "-f", help="Workspace folder (defaults to cwd)"
    ),
    resume: bool = typer.Option(
        False, "--resume", "-r", help="Resume a previous chat session"
    ),
    no_update: bool = typer.Option(
        False, "--no-update", help="Skip the auto-update check for this run "
        "(same as ANTON_DISABLE_AUTOUPDATES=true)"
    ),
) -> None:
    """Anton — a self-evolving autonomous system."""
    from anton.diagnostics import configure_logging
    configure_logging()
    settings = _private_startup_settings(folder=folder)

    # Must run before anything reads a key off `settings`, and before
    # `_ensure_workspace` promotes the project vault into os.environ.
    #
    # Never fatal. This is `@app.callback(invoke_without_command=True)`, so an
    # OSError escaping here would kill EVERY `anton` invocation — subcommands
    # included, before terms consent — on a container with no writable home or
    # a read-only checkout. Migrating is a convenience; not migrating just
    # leaves the machine as it was.
    try:
        migrated = _reconcile_publish_identity(settings)
    except OSError as exc:
        console.print(f"[anton.muted]  Could not tidy saved publish keys: {escape(str(exc))}[/]")
        migrated = False
    if migrated:
        from anton.config.settings import AntonSettings

        settings = AntonSettings()
        settings.resolve_workspace(folder)

    if not settings.terms_consent:
        _ensure_terms_consent(console, settings)

    from anton.updater import check_and_update

    if not no_update and check_and_update(console, settings):
        # Mark the env before replacing the process so the next invocation
        # skips the update check and doesn't loop.
        os.environ["_ANTON_UPDATED"] = "1"
        _reexec()

    ctx.ensure_object(dict)
    ctx.obj["settings"] = settings

    from anton.analytics import send_event

    send_event(
        settings,
        "anton_started",
        has_mdb_key="1" if settings.minds_api_key else "0",
    )

    if ctx.invoked_subcommand is None:
        from anton.chat import run_chat

        _ensure_workspace(settings)
        first_run = False
        desktop_first_run = False
        if not _has_api_key(settings):
            _onboard(settings)
            first_run = not settings.first_run_done
        else:
            from anton.channel.branding import render_banner

            render_banner(console)
            # Desktop app: API key set by GUI but first_run_done never set
            if not settings.first_run_done:
                desktop_first_run = True
        run_chat(
            console,
            settings,
            resume=resume,
            first_run=first_run,
            desktop_first_run=desktop_first_run,
        )


def _has_api_key(settings) -> bool:
    """Check if any LLM provider is fully configured."""
    providers = {settings.planning_provider, settings.coding_provider}
    for p in providers:
        if p == "anthropic" and not (
            settings.anthropic_api_key or os.environ.get("ANTHROPIC_API_KEY")
        ):
            return False
        if p in ("openai", "openai-compatible") and not (
            settings.openai_api_key or os.environ.get("OPENAI_API_KEY")
        ):
            return False
    return True


def _onboard(settings) -> None:
    """First-time onboarding: animated robot talking the intro + LLM provider selection.

    What it saves goes to the global vault, or to this run's stand-in while
    ``~/.anton/.env`` went unread (`anton.chat._global_vault`).
    """
    from anton.chat import _global_vault

    ws = _global_vault(console)

    _INTRO_LINES = [
        "Hi Boss! I'm Anton, your AI coworker.",
        "",
        "For the best experience, I recommend MindsHub as your LLM Provider:",
        "",
        "  \u2713 Latest frontier models",
        "  \u2713 Faster responses",
        "  \u2713 Cost optimized",
        "  \u2713 Secure data connectors",
    ]

    if sys.stdout.isatty():
        _run_and_close(
            _animate_onboard(
                console, __version__, _INTRO_LINES, settings=settings, ws=ws
            )
        )
    else:
        # Static fallback for non-interactive terminals
        from anton.channel.branding import render_banner

        render_banner(console, animate=False)
        console.print()
        for line in _INTRO_LINES:
            console.print(line)


def _ensure_api_key(settings) -> None:
    if not _has_api_key(settings):
        _onboard(settings)


async def _animate_onboard(
    console, version: str, intro_lines: list[str], *, settings, ws
) -> None:
    """Animate the robot talking while typing out the intro text below."""
    from anton.channel.branding import (
        _MOUTH_SMILE,
        _MOUTH_TALK,
        _build_robot_text,
        pick_tagline,
    )

    tagline = pick_tagline()
    char_delay = 0.02
    line_pause = 0.15
    char_count = 0  # drives mouth animation

    def _build_frame(mouth: str, typed_lines: list[str]) -> Text:
        """Build robot + separator + typed text as a single renderable."""
        frame = _build_robot_text(mouth, "\u2661\u2661\u2661\u2661")
        frame.append(f" {'━' * 40}\n", style="bold cyan")
        frame.append(f' v{version} \u2014 "{tagline}"\n', style="dim")
        frame.append("\n")
        frame.append("anton> ", style="anton.prompt")
        for line in typed_lines:
            frame.append(line)
        return frame

    with Live(
        _build_frame(_MOUTH_SMILE, []),
        console=console,
        refresh_per_second=30,
        transient=True,
    ) as live:
        await asyncio.sleep(0.4)

        typed_so_far: list[str] = []

        for line in intro_lines:
            if line == "":
                typed_so_far.append("\n")
                live.update(_build_frame(_MOUTH_SMILE, typed_so_far))
                await asyncio.sleep(line_pause)
                continue

            # Type out each character
            current = ""
            for ch in line:
                current += ch
                char_count += 1
                mouth = _MOUTH_TALK[char_count % 2]
                live.update(_build_frame(mouth, typed_so_far + [current]))
                await asyncio.sleep(char_delay)

            typed_so_far.append(current + "\n")
            live.update(_build_frame(_MOUTH_SMILE, typed_so_far))
            await asyncio.sleep(line_pause)

        # Hold final frame briefly
        await asyncio.sleep(0.3)

    # Print the static final state
    from anton.channel.branding import _render_robot_static

    _render_robot_static(console, "\u2661\u2661\u2661\u2661")
    console.print(f"[anton.glow] {'━' * 40}[/]")
    console.print(f' v{version} \u2014 [anton.muted]"{tagline}"[/]')
    console.print()
    console.print("[anton.prompt]anton>[/] ", end="")
    first_text = True
    for line in intro_lines:
        if line == "":
            if not first_text:
                console.print()
        elif line.startswith("  \u2713"):
            first_text = False
            console.print(f"  [anton.success]\u2713[/] {line[4:]}")
        else:
            first_text = False
            console.print(line)

    console.print()
    console.print(f"[anton.glow] {'━' * 40}[/]")
    console.print()
    _print_provider_choices()

    while True:
        choice = await prompt_or_cancel(
            "(anton) Choose LLM Provider",
            choices=["1", "2"],
            default="1",
            allow_cancel=False,
        )

        try:
            if choice == "1":
                _setup_minds(settings, ws)
            elif choice == "2":
                _setup_other_provider(settings, ws)
            break  # success
        except _SetupRetry:
            console.print()
            _print_provider_choices()
            continue

    # Reload env vars so the scratchpad subprocess inherits them
    ws.apply_env_to_process()

    # Summary
    console.print()
    console.print(f"[anton.glow] {'━' * 40}[/]")
    console.print()
    provider_label = settings.planning_provider
    model_label = settings.planning_model
    if provider_label == "openai-compatible":
        provider_label = openai_compatible_label(settings)
    console.print(f"  [anton.muted]Provider:[/] [anton.cyan]{provider_label}[/]")
    console.print(f"  [anton.muted]Model:[/]    [anton.cyan]{model_label}[/]")
    console.print()


class _SetupRetry(Exception):
    """Raised by setup functions to go back to provider selection."""

    pass


def _setup_prompt(
    label: str, default: str | None = None, is_password: bool = False
) -> str:
    """Prompt for input with ESC-to-go-back and a bottom toolbar hint.

    Returns the user's input string.
    Raises _SetupRetry if the user presses ESC.
    Works both from sync context (onboarding) and async context (/setup).
    """
    from prompt_toolkit import PromptSession
    from prompt_toolkit.formatted_text import HTML
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.styles import Style as PTStyle

    _esc_pressed = False

    bindings = KeyBindings()

    @bindings.add("escape")
    def _on_esc(event):
        nonlocal _esc_pressed
        _esc_pressed = True
        event.app.exit(result="")

    pt_style = PTStyle.from_dict(
        {
            "bottom-toolbar": "noreverse nounderline bg:default",
        }
    )

    def _toolbar():
        return HTML("<style fg='#ff69b4'>\u23f5\u23f5 Esc to go back</style>")

    suffix = f" ({default}):" if default else ":"
    session: PromptSession[str] = PromptSession(
        mouse_support=False,
        bottom_toolbar=_toolbar,
        style=pt_style,
        key_bindings=bindings,
        is_password=is_password,
    )

    # Use async prompt if inside a running event loop, sync otherwise
    try:
        asyncio.get_running_loop()
        in_async = True
    except RuntimeError:
        in_async = False

    suffix = suffix + '\u2009'
    if in_async:
        # We're inside an async context (e.g. /setup from chat loop)
        # Run prompt_toolkit in a thread to avoid nested event loop conflict
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(session.prompt, f"  {label}{suffix}")
            result = future.result()
    else:
        result = session.prompt(f"  {label}{suffix}")

    if _esc_pressed:
        console.print("  [anton.muted]Going back...[/]")
        raise _SetupRetry()

    if not result and default:
        return default
    return result


def _print_provider_choices() -> None:
    """Print the LLM-provider menu (shared by first-run onboarding and retry)."""
    console.print(
        "  [bold]1[/]  [link=https://mindshub.ai][anton.cyan]MindsHub[/][/link] [anton.success](recommended)[/]"
    )
    console.print(
        "  [bold]2[/]  [anton.cyan]Bring your own key[/] [anton.muted]Anthropic / OpenAI / Gemini[/]"
    )
    console.print()


def _setup_minds(settings, ws) -> None:
    """Set up MindsHub as the LLM provider.

    The host is not user-editable — same as the Electron onboarding, where
    MINDS_API_BASE is baked per build. Operators/QA point anton at staging or
    a self-hosted server via the ANTON_MINDS_URL env var (honored here so
    setup doesn't clobber it back to prod); there is no prompt for it.
    """
    console.print()

    minds_url = (
        os.environ.get("ANTON_MINDS_URL", "").strip() or "https://api.mindshub.ai"
    ).rstrip("/")

    console.print(
        "  [anton.muted]If you don't have an API key yet, we'll help you create one — it takes a few seconds.[/]"
    )
    console.print()
    has_key = Confirm.ask(
        "  Do you have a MindsHub API key?",
        default=True,
        console=console,
    )
    if not has_key:
        webbrowser.open(
            "https://auth.mindshub.ai/auth/realms/mindsdb/protocol/openid-connect/registrations?client_id=public-client&response_type=code&scope=openid&redirect_uri=https%3A%2F%2Fconsole.mindshub.ai"
        )
        console.print()

    while True:
        api_key = _setup_prompt("API key", is_password=True)
        if api_key.strip():
            break
        console.print("  [anton.warning]Please enter your API key.[/]")
    api_key = api_key.strip()

    # Store Minds credentials
    settings.minds_api_key = api_key
    settings.minds_url = minds_url
    ws.set_secret("ANTON_MINDS_API_KEY", api_key)
    ws.set_secret("ANTON_MINDS_URL", minds_url)

    # Test connection with a spinner

    ssl_verify = True
    llm_ok = False
    rate_limited = False
    error_detail: str | None = None

    with Live(Spinner("dots", text="  Connecting...", style="anton.cyan"), console=console, transient=True):
        # Resolve the models from the live catalogue first, then probe with
        # the model we're about to configure — a passing probe validates the
        # actual configuration, not a hardcoded alias (ENG-1140).
        models, result = resolve_and_probe(minds_url, api_key, verify=True)
        if result.rate_limited:
            rate_limited = True
            error_detail = result.error
        elif result.ok:
            llm_ok = True
        elif result.http_status is not None:
            # The server answered — TLS worked, so retrying without SSL
            # verification cannot change the outcome.
            error_detail = result.error
        else:
            error_detail = result.error
            models, result_no_ssl = resolve_and_probe(
                minds_url, api_key, verify=False
            )
            if result_no_ssl.rate_limited:
                rate_limited = True
                error_detail = result_no_ssl.error
            elif result_no_ssl.ok:
                ssl_verify = False
                llm_ok = True
            else:
                error_detail = result_no_ssl.error or error_detail

    if llm_ok and not ssl_verify:
        console.print("  [anton.warning]SSL certificate verification failed.[/]")
        skip_ssl = Confirm.ask(
            "  Continue without SSL verification?",
            default=False,
            console=console,
        )
        if not skip_ssl:
            llm_ok = False

    if llm_ok:
        console.print("  [anton.success]Connected[/]")
        settings.planning_provider = "openai-compatible"
        settings.coding_provider = "openai-compatible"
        settings.planning_model = models.planning
        settings.coding_model = models.coding
        settings.minds_ssl_verify = ssl_verify
        # Same host rule as the probe (test_llm) — the persisted base must be
        # the URL the probe validated, or "Connected" lies about the config
        # that gets saved (e.g. a /v1-suffixed ANTON_MINDS_URL would double).
        derived_base_url = minds_v1_base(minds_url)
        settings.openai_api_key = api_key
        settings.openai_base_url = derived_base_url
        ws.set_secret("ANTON_PLANNING_PROVIDER", "openai-compatible")
        ws.set_secret("ANTON_CODING_PROVIDER", "openai-compatible")
        ws.set_secret("ANTON_PLANNING_MODEL", models.planning)
        ws.set_secret("ANTON_CODING_MODEL", models.coding)
        ws.set_secret("ANTON_MINDS_SSL_VERIFY", "true" if ssl_verify else "false")
        ws.set_secret("ANTON_OPENAI_API_KEY", api_key)
        ws.set_secret("ANTON_OPENAI_BASE_URL", derived_base_url)
    elif rate_limited:
        # A 429 here is usually the TPM/RPM limiter, not an exhausted
        # allowance (wallet-empty is a 402) — so lead with the provider's own
        # message and keep the top-up advice secondary.
        # escape(): the provider's text is interpolated into Rich markup, and
        # a message containing [...] that Rich reads as a bad style tag raises
        # MarkupError — crashing setup instead of reporting the error it was
        # added to surface (#317 review).
        console.print(
            f"  [anton.error]"
            f"{escape(error_detail) if error_detail else 'Rate limit or token limit exceeded.'}[/]"
        )
        console.print(
            "  [anton.muted]Rate limits clear on their own — try again in a moment. "
            "If you're out of tokens, visit https://console.mindshub.ai to upgrade or top up.[/]"
        )
        raise _SetupRetry()
    else:
        if error_detail:
            console.print(
                f"  [anton.error]Could not connect: {escape(error_detail)}[/]"
            )
        else:
            console.print(
                "  [anton.error]Could not connect. Check your API key and URL.[/]"
            )
        retry = Confirm.ask("  Try again?", default=True, console=console)
        if retry:
            _setup_minds(settings, ws)
        else:
            raise _SetupRetry()


def _setup_other_provider(settings, ws) -> None:
    """Set up Anthropic, OpenAI, Gemini, or custom OpenAI-compatible as the LLM provider."""
    console.print()
    for label, idx in [
        ("Anthropic", "1"),
        ("OpenAI", "2"),
        ("Google Gemini", "3"),
        ("OpenAI-compatible (custom endpoint)", "4"),
    ]:
        line = Text()
        line.append(f"  {idx} ", style="bold")
        line.append(label, style="anton.cyan")
        console.print(line)
    console.print()

    choice = _setup_prompt("Provider", default="1").strip().lower()

    if choice in ("1", "anthropic"):
        _setup_anthropic(settings, ws)
    elif choice in ("2", "openai"):
        _setup_openai(settings, ws)
    elif choice in ("3", "gemini", "google"):
        _setup_gemini(settings, ws)
    elif choice in ("4", "custom", "compatible"):
        _setup_custom_openai(settings, ws)
    else:
        console.print(
            f"  [anton.warning]Unknown provider '{choice}', using Anthropic.[/]"
        )
        _setup_anthropic(settings, ws)

    settings.minds_url = None
    settings.minds_api_key = None
    ws.set_secret("ANTON_MINDS_URL", "")
    ws.set_secret("ANTON_MINDS_API_KEY", "")


def _validate_with_spinner(console, label: str, fn) -> None:
    """Run a validation function with a spinner, print result."""
    with Live(
        Spinner("dots", text=f"  Validating {escape(label)}...", style="anton.cyan"),
        console=console,
        transient=True,
    ):
        fn()
    console.print(f"  [anton.success]Validated[/] [anton.muted]{escape(label)}[/]")


def _normalize_probe_text(text: str | None) -> str:
    """Normalize a tiny probe response for exact-match validation."""
    if not text:
        return ""
    return text.strip().lower().rstrip(".!?")


def _validate_openai_probe_response(response) -> None:
    """Accept a short successful probe, including truncated completions."""
    if not getattr(response, "choices", None):
        raise ValueError("OpenAI validation returned no choices.")

    choice = response.choices[0]
    finish_reason = getattr(choice, "finish_reason", None)
    message = getattr(choice, "message", None)
    content = _normalize_probe_text(getattr(message, "content", None))

    # Accept any non-empty response — different providers may not follow
    # "Reply with exactly: pong" precisely (e.g. Gemini may think first)
    if content:
        return

    if finish_reason == "length":
        raise ValueError(
            "Validation response was truncated before any content was returned. The model may need a higher token limit."
        )

    raise ValueError(f"Unexpected validation response: {content or '<empty>'}")


def _handle_retry(settings, ws, console, retry_fn) -> None:
    from rich.prompt import Prompt
    choice = Prompt.ask(
        "  Retry, or switch provider?",
        choices=["retry", "switch", "r", "s"],
        default="retry",
        console=console,
    )
    if choice in ("retry", "r"):
        retry_fn(settings, ws)
    else:
        raise _SetupRetry()


def _is_transient_error(exc: Exception) -> bool:
    """Check if an exception is a transient server error (overloaded, 502, 529, timeout)."""
    msg = str(exc).lower()
    return any(k in msg for k in ("overloaded", "529", "502", "503", "timeout", "temporarily unavailable"))


def _setup_anthropic(settings, ws) -> None:
    """Set up Anthropic with a single model for both reasoning and coding."""

    import anthropic

    console.print()
    while True:
        api_key = _setup_prompt("API key", is_password=True)
        if api_key.strip():
            break
        console.print("  [anton.warning]Please enter your API key.[/]")
    api_key = api_key.strip()

    model = _setup_prompt("Model", default="claude-sonnet-4-6").strip()

    try:

        def _test():
            client = anthropic.Anthropic(api_key=api_key)
            client.messages.create(
                model=model,
                max_tokens=1,
                messages=[{"role": "user", "content": "ping"}],
            )

        _validate_with_spinner(console, model, _test)
    except anthropic.AuthenticationError:
        console.print("  [anton.error]Authentication failed. Check your API key.[/]")
        _handle_retry(settings, ws, console, retry_fn=_setup_anthropic)
        return
    except Exception as exc:
        if _is_transient_error(exc):
            console.print("  [anton.warning]The server is temporarily overloaded. This usually resolves in a few seconds.[/]")
        else:
            console.print(f"  [anton.error]Failed:[/] {exc}")
        _handle_retry(settings, ws, console, retry_fn=_setup_anthropic)
        return

    settings.anthropic_api_key = api_key
    settings.planning_provider = "anthropic"
    settings.coding_provider = "anthropic"
    settings.planning_model = model
    settings.coding_model = model
    ws.set_secret("ANTON_ANTHROPIC_API_KEY", api_key)
    ws.set_secret("ANTON_PLANNING_PROVIDER", "anthropic")
    ws.set_secret("ANTON_CODING_PROVIDER", "anthropic")
    ws.set_secret("ANTON_PLANNING_MODEL", model)
    ws.set_secret("ANTON_CODING_MODEL", model)


def _setup_openai(settings, ws) -> None:
    """Set up OpenAI with a single model for both reasoning and coding."""
    console.print()
    while True:
        api_key = _setup_prompt("API key", is_password=True)
        if api_key.strip():
            break
        console.print("  [anton.warning]Please enter your API key.[/]")
    api_key = api_key.strip()

    model = _setup_prompt("Model", default="gpt-5.4").strip()

    try:

        def _test():
            client = openai.OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                **build_chat_completion_kwargs(
                    model=model,
                    messages=[{"role": "user", "content": "Reply with exactly: pong"}],
                    max_tokens=16,
                )
            )
            _validate_openai_probe_response(response)

        _validate_with_spinner(console, model, _test)
    except openai.AuthenticationError:
        console.print("  [anton.error]Authentication failed. Check your API key.[/]")
        _handle_retry(settings, ws, console, retry_fn=_setup_openai)
        return
    except Exception as exc:
        if _is_transient_error(exc):
            console.print("  [anton.warning]The server is temporarily overloaded. This usually resolves in a few seconds.[/]")
        else:
            console.print(f"  [anton.error]Failed:[/] {exc}")
        _handle_retry(settings, ws, console, retry_fn=_setup_openai)
        return

    settings.openai_api_key = api_key
    settings.openai_base_url = None
    settings.planning_provider = "openai"
    settings.coding_provider = "openai"
    settings.planning_model = model
    settings.coding_model = model
    ws.set_secret("ANTON_OPENAI_API_KEY", api_key)
    ws.set_secret("ANTON_OPENAI_BASE_URL", "")
    ws.set_secret("ANTON_PLANNING_PROVIDER", "openai")
    ws.set_secret("ANTON_CODING_PROVIDER", "openai")
    ws.set_secret("ANTON_PLANNING_MODEL", model)
    ws.set_secret("ANTON_CODING_MODEL", model)


def _setup_gemini(settings, ws) -> None:
    """Set up Google Gemini via its OpenAI-compatible endpoint."""
    _GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

    console.print()
    console.print(
        "  [anton.muted]Get an API key at[/] [link=https://aistudio.google.com/apikey][anton.cyan]aistudio.google.com/apikey[/][/link]"
    )
    console.print()
    while True:
        api_key = _setup_prompt("API key", is_password=True)
        if api_key.strip():
            break
        console.print("  [anton.warning]Please enter your API key.[/]")
    api_key = api_key.strip()

    model = _setup_prompt("Model", default="gemini-3-flash-preview").strip()

    try:

        def _test():
            client = openai.OpenAI(api_key=api_key, base_url=_GEMINI_BASE_URL)
            response = client.chat.completions.create(
                **build_chat_completion_kwargs(
                    model=model,
                    messages=[{"role": "user", "content": "Reply with exactly: pong"}],
                    max_tokens=256,
                )
            )
            _validate_openai_probe_response(response)

        _validate_with_spinner(console, model, _test)
    except openai.AuthenticationError:
        console.print("  [anton.error]Authentication failed. Check your API key.[/]")
        _handle_retry(settings, ws, console, retry_fn=_setup_gemini)
        return
    except Exception as exc:
        if _is_transient_error(exc):
            console.print("  [anton.warning]The server is temporarily overloaded. This usually resolves in a few seconds.[/]")
        else:
            console.print(f"  [anton.error]Failed:[/] {exc}")
        _handle_retry(settings, ws, console, retry_fn=_setup_gemini)
        return

    settings.openai_api_key = api_key
    settings.openai_base_url = _GEMINI_BASE_URL
    settings.planning_provider = "openai-compatible"
    settings.coding_provider = "openai-compatible"
    settings.planning_model = model
    settings.coding_model = model
    ws.set_secret("ANTON_OPENAI_API_KEY", api_key)
    ws.set_secret("ANTON_OPENAI_BASE_URL", _GEMINI_BASE_URL)
    ws.set_secret("ANTON_PLANNING_PROVIDER", "openai-compatible")
    ws.set_secret("ANTON_CODING_PROVIDER", "openai-compatible")
    ws.set_secret("ANTON_PLANNING_MODEL", model)
    ws.set_secret("ANTON_CODING_MODEL", model)



def _strip_to_azure_endpoint(raw_url: str) -> str:
    """Return only the scheme+host of a URL, stripping any path/query.

    AzureOpenAI constructs the deployment path internally, so the endpoint
    must not include /openai/deployments/... or ?api-version=...
    """
    from urllib.parse import urlparse
    parsed = urlparse(raw_url if "://" in raw_url else f"https://{raw_url}")
    scheme = parsed.scheme or "https"
    host = parsed.netloc or parsed.path
    return f"{scheme}://{host}"


def _endpoint_url_with_scheme(*, typed: str) -> str:
    """Return the endpoint URL the user typed, with a scheme added when it has none.

    A typed ``http://`` or ``https://`` (any case) is kept as typed. Without
    one, a host that ``classify_base_url`` calls local gets ``http://``,
    since local servers such as Ollama and LM Studio usually serve plain
    HTTP. Every other host gets ``https://``, so the API key does not cross
    the internet in clear text. A string whose host cannot be parsed also
    gets ``https://``.
    """
    if typed.lower().startswith(("http://", "https://")):
        return typed
    # The "//" marks where the host starts. Without it, ``classify_base_url``
    # reads a typed URL that holds "//" (``localhost:11434//v1``) as it
    # stands and finds no host.
    scheme = "http" if classify_base_url(f"//{typed}") == ENDPOINT_LOCAL else "https"
    return f"{scheme}://{typed}"


def _setup_custom_openai(settings, ws) -> None:
    """Set up a custom OpenAI-compatible endpoint (Ollama, vLLM, Together, Groq, LM Studio, Azure, etc.)."""
    console.print()
    console.print(
        "  [anton.muted]Works with Ollama, vLLM, Together, Groq, LM Studio, or any OpenAI-compatible API.[/]"
    )
    console.print()

    while True:
        typed_url = _setup_prompt("Base URL (e.g. http://localhost:11434/v1)").strip()
        if typed_url:
            break
        console.print("  [anton.warning]Base URL is required.[/]")
    base_url = _endpoint_url_with_scheme(typed=typed_url)
    if base_url == f"https://{typed_url}":
        console.print(
            f"  [anton.muted]Using {escape(base_url)}. Type http:// or https:// to choose the scheme.[/]"
        )

    api_key = _setup_prompt(
        "API key (Enter to skip if not needed)", is_password=True
    ).strip()
    if not api_key:
        api_key = "not-needed"  # OpenAI SDK requires a non-empty key

    while True:
        model = _setup_prompt("Model name").strip()
        if model:
            break
        console.print("  [anton.warning]Model name is required.[/]")

    api_version = _setup_prompt(
        "API version (leave blank for standard endpoints, required for Azure)"
    ).strip() or None
    if api_version and _is_azure_endpoint(base_url):
        # Strip path/query — AzureOpenAI builds the deployment URL internally.
        base_url = _strip_to_azure_endpoint(base_url)

    base_url = base_url.rstrip("/")

    try:

        def _test():
            if api_version and _is_azure_endpoint(base_url):
                client = AzureOpenAI(
                    azure_endpoint=base_url,
                    api_key=api_key,
                    api_version=api_version,
                )
            elif api_version:
                client = openai.OpenAI(
                    api_key=api_key,
                    base_url=base_url,
                    default_query={"api-version": api_version},
                )
            else:
                client = openai.OpenAI(api_key=api_key, base_url=base_url)
            response = client.chat.completions.create(
                **build_chat_completion_kwargs(
                    model=model,
                    messages=[{"role": "user", "content": "Reply with exactly: pong"}],
                    max_tokens=256,
                )
            )
            _validate_openai_probe_response(response)

        _validate_with_spinner(console, f"{model} at {base_url}", _test)
    except Exception as exc:
        if _is_transient_error(exc):
            console.print("  [anton.warning]The server is temporarily overloaded. This usually resolves in a few seconds.[/]")
        else:
            console.print(f"  [anton.error]Failed:[/] {exc}")
        _handle_retry(settings, ws, console, retry_fn=_setup_custom_openai)
        return

    settings.openai_api_key = api_key
    settings.openai_base_url = base_url
    settings.openai_api_version = api_version
    settings.planning_provider = "openai-compatible"
    settings.coding_provider = "openai-compatible"
    settings.planning_model = model
    settings.coding_model = model
    ws.set_secret("ANTON_OPENAI_API_KEY", api_key)
    ws.set_secret("ANTON_OPENAI_BASE_URL", base_url)
    ws.set_secret("ANTON_OPENAI_API_VERSION", api_version or "")
    ws.set_secret("ANTON_PLANNING_PROVIDER", "openai-compatible")
    ws.set_secret("ANTON_CODING_PROVIDER", "openai-compatible")
    ws.set_secret("ANTON_PLANNING_MODEL", model)
    ws.set_secret("ANTON_CODING_MODEL", model)

    # The custom endpoint is generic openai-compatible (i.e. NOT mdb.ai
    # passthrough), so the LLM provider doesn't expose web_search natively.
    # Offer to configure Exa or Brave so the agent has search available.
    # Skip the prompt in non-interactive contexts (tests, CI) — the user can
    # always run ``anton setup-search`` later.
    if not _looks_like_mdb_ai(base_url, settings) and sys.stdout.isatty():
        console.print()
        console.print(
            "  [anton.muted]Web search needs an external provider on this endpoint. "
            "You can configure one now or run [bold]anton setup-search[/] later.[/]"
        )
        try:
            _setup_search_provider(settings, ws)
        except _SetupRetry:
            # User pressed ESC out of the search-provider step — that's fine,
            # the LLM is already configured. They can rerun `anton setup-search`.
            pass


def _looks_like_mdb_ai(base_url: str, settings) -> bool:
    """Match the same condition LLMClient.from_settings uses for mdb.ai."""
    base = (base_url or "").rstrip("/").lower()
    minds = (getattr(settings, "minds_url", None) or "").rstrip("/").lower()
    if not minds:
        return False
    return base == minds or base == f"{minds}/api/v1"


def _current_search_label(settings) -> str:
    """Human-readable summary of the currently-configured search provider.

    Returns ``"none"`` if nothing is set, otherwise the provider name plus a
    masked tail of the stored key so the user can recognize which key is
    active without exposing it.
    """
    provider = (getattr(settings, "external_search_provider", None) or "").lower()
    if not provider:
        return "none"
    if provider == "exa":
        key = getattr(settings, "exa_api_key", None) or ""
        label = "Exa.ai"
    elif provider == "brave":
        key = getattr(settings, "brave_api_key", None) or ""
        label = "Brave Search"
    else:
        return provider
    if len(key) >= 4:
        return f"{label} (key: ****{key[-4:]})"
    return label


def _skip_search_provider(settings, ws) -> None:
    """Disable ``web_search``. If a provider was configured, confirm first
    so a stray keystroke can't silently wipe a working setup."""
    if settings.external_search_provider:
        current = _current_search_label(settings)
        confirm = _setup_prompt(
            f"Disable web_search and clear current config ({current})? [y/N]",
            default="N",
        ).strip().lower()
        if confirm not in ("y", "yes"):
            console.print("  [anton.muted]Keeping current search provider.[/]")
            return
    settings.external_search_provider = None
    ws.set_secret("ANTON_EXTERNAL_SEARCH_PROVIDER", "")
    console.print(
        "  [anton.muted]web_search will be unavailable until you run "
        "[bold]anton setup-search[/].[/]"
    )


def _setup_search_provider(settings, ws) -> None:
    """Configure an external search provider (Exa.ai or Brave Search).

    Used by Case 3 in the web-tools design (generic OpenAI-compatible endpoints
    that don't have a native ``web_search`` capability). The user picks a
    provider and supplies a key; we validate the key with a probe call before
    persisting it to the global ``~/.anton/.env`` so it survives across
    sessions and workspaces — same scope as the LLM provider keys.
    """
    console.print()
    console.print("[anton.cyan]Search provider[/]")
    console.print(
        f"  [anton.muted]Currently:[/] {_current_search_label(settings)}"
    )
    console.print()
    console.print(
        "  [bold]1[/]  [link=https://exa.ai][anton.cyan]Exa.ai[/][/link] "
        "[anton.muted]AI-native semantic search[/]"
    )
    console.print(
        "  [bold]2[/]  [link=https://brave.com/search/api][anton.cyan]Brave Search[/][/link] "
        "[anton.muted]privacy-focused web search[/]"
    )
    console.print("  [bold]3[/]  [anton.muted]Skip — disable web_search[/]")
    console.print()

    # ``_setup_prompt`` (prompt_toolkit) gives us ESC-to-go-back support and
    # matches every other ``_setup_*`` helper in this file. Loop on invalid
    # input — the underlying prompt has no built-in choice validation.
    while True:
        choice = _setup_prompt("Choose [1/2/3]", default="1").strip()
        if choice in ("1", "2", "3"):
            break
        console.print("  [anton.warning]Please enter 1, 2, or 3.[/]")

    if choice == "3":
        _skip_search_provider(settings, ws)
        return

    if choice == "1":
        _setup_exa(settings, ws)
    else:
        _setup_brave(settings, ws)


def _setup_exa(settings, ws) -> None:
    """Collect and validate an Exa.ai API key."""
    console.print()
    console.print(
        "  [anton.muted]Get an API key at "
        "[link=https://dashboard.exa.ai/api-keys]"
        "[anton.cyan]dashboard.exa.ai/api-keys[/][/link][/]"
    )
    console.print()

    while True:
        api_key = _setup_prompt("Exa API key", is_password=True)
        if api_key.strip():
            break
        console.print("  [anton.warning]Please enter your API key.[/]")
    api_key = api_key.strip()

    try:

        def _test():
            # Sync httpx call — _validate_with_spinner runs us inside a Live.
            import httpx2 as _httpx

            resp = _httpx.post(
                "https://api.exa.ai/search",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"query": "anton ping", "num_results": 1},
                timeout=15.0,
            )
            if resp.status_code in (401, 403):
                raise PermissionError("Authentication failed. Check your API key.")
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")

        _validate_with_spinner(console, "Exa.ai", _test)
    except PermissionError as exc:
        console.print(f"  [anton.error]{exc}[/]")
        _handle_search_retry(settings, ws, last_provider="exa")
        return
    except Exception as exc:
        if _is_transient_error(exc):
            console.print("  [anton.warning]Search service is temporarily overloaded.[/]")
        else:
            console.print(f"  [anton.error]Failed:[/] {exc}")
        _handle_search_retry(settings, ws, last_provider="exa")
        return

    settings.external_search_provider = "exa"
    settings.exa_api_key = api_key
    ws.set_secret("ANTON_EXTERNAL_SEARCH_PROVIDER", "exa")
    ws.set_secret("ANTON_EXA_API_KEY", api_key)
    console.print("  [anton.success]Exa.ai configured.[/]")


def _setup_brave(settings, ws) -> None:
    """Collect and validate a Brave Search API key."""
    console.print()
    console.print(
        "  [anton.muted]Get an API key at "
        "[link=https://api.search.brave.com/app/keys]"
        "[anton.cyan]api.search.brave.com/app/keys[/][/link][/]"
    )
    console.print()

    while True:
        api_key = _setup_prompt("Brave Search API key", is_password=True)
        if api_key.strip():
            break
        console.print("  [anton.warning]Please enter your API key.[/]")
    api_key = api_key.strip()

    try:

        def _test():
            import httpx2 as _httpx

            resp = _httpx.get(
                "https://api.search.brave.com/res/v1/web/search",
                headers={
                    "X-Subscription-Token": api_key,
                    "Accept": "application/json",
                },
                params={"q": "anton ping", "count": 1},
                timeout=15.0,
            )
            if resp.status_code in (401, 403):
                raise PermissionError("Authentication failed. Check your API key.")
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")

        _validate_with_spinner(console, "Brave Search", _test)
    except PermissionError as exc:
        console.print(f"  [anton.error]{exc}[/]")
        _handle_search_retry(settings, ws, last_provider="brave")
        return
    except Exception as exc:
        if _is_transient_error(exc):
            console.print("  [anton.warning]Search service is temporarily overloaded.[/]")
        else:
            console.print(f"  [anton.error]Failed:[/] {exc}")
        _handle_search_retry(settings, ws, last_provider="brave")
        return

    settings.external_search_provider = "brave"
    settings.brave_api_key = api_key
    ws.set_secret("ANTON_EXTERNAL_SEARCH_PROVIDER", "brave")
    ws.set_secret("ANTON_BRAVE_API_KEY", api_key)
    console.print("  [anton.success]Brave Search configured.[/]")


def _handle_search_retry(settings, ws, *, last_provider: str) -> None:
    """Retry the same provider, switch to the other, or skip web_search.

    ``last_provider`` is the provider whose probe just failed (``"exa"`` or
    ``"brave"``). ``retry`` re-enters that same helper so the user can fix a
    typo without re-picking from the menu; ``switch`` re-shows the picker so
    they can try the other provider; ``skip`` clears the config (with the
    standard confirm if a previous provider was set).
    """
    other = "Brave Search" if last_provider == "exa" else "Exa.ai"
    while True:
        choice = _setup_prompt(
            f"Retry, switch to {other}, or skip? [r/s/k]",
            default="r",
        ).strip().lower()
        if choice in ("r", "retry", "s", "switch", "k", "skip"):
            break
        console.print("  [anton.warning]Please enter r, s, or k.[/]")

    if choice in ("r", "retry"):
        # Jump back into the same provider's helper — no menu detour.
        if last_provider == "exa":
            _setup_exa(settings, ws)
        else:
            _setup_brave(settings, ws)
    elif choice in ("s", "switch"):
        # Show the picker so the user can pick the other provider.
        _setup_search_provider(settings, ws)
    else:
        _skip_search_provider(settings, ws)


@app.command("setup")
def setup(ctx: typer.Context) -> None:
    """Configure provider, model, and API key."""
    settings = _get_settings(ctx)
    _ensure_workspace(settings)
    _onboard(settings)
    console.print("[anton.success]Setup complete.[/]")


@app.command("setup-search")
def setup_search(ctx: typer.Context) -> None:
    """Configure an external search provider (Exa.ai or Brave Search).

    Only used when the active LLM endpoint is a generic OpenAI-compatible
    third-party (i.e. NOT Anthropic, OpenAI BYOK, or the mdb.ai passthrough —
    those expose web_search natively on the LLM provider's key). The chosen
    key is persisted to the global ``~/.anton/.env`` so it survives across
    sessions and workspaces, exactly like LLM provider keys.
    """
    from anton.chat import _global_vault

    settings = _get_settings(ctx)
    _ensure_workspace(settings)
    # Search-provider keys live globally — same scope as LLM keys.
    global_ws = _global_vault(console)
    try:
        _setup_search_provider(settings, global_ws)
    except _SetupRetry:
        console.print("  [anton.muted]Cancelled.[/]")
        return
    global_ws.apply_env_to_process()
    console.print("[anton.success]Search provider setup complete.[/]")


@app.command("dashboard")
def dashboard() -> None:
    """Show the Anton status dashboard."""
    from anton.channel.branding import render_dashboard

    render_dashboard(console)


def _history_directory(settings) -> Path:
    """Secure the project's default history root before a store can create it.

    A folder that can't be made private, such as one on a read-only
    filesystem, is listed as it is (`_open_anton_dir`). One anton refuses
    ends the command with a message (`_exit_refused_project`).
    """
    from anton.utils.private_dir import PrivateFolderRefused

    directory = Path(settings.memory_dir)
    anton_dir = settings.workspace_path / ".anton"
    if Path(os.path.abspath(directory)).is_relative_to(anton_dir):
        try:
            _open_anton_dir(base=settings.workspace_path, shown=str(anton_dir))
        except PrivateFolderRefused as exc:
            _exit_refused_project(anton_dir=anton_dir, exc=exc)
    return directory


@app.command("sessions")
def list_sessions(ctx: typer.Context) -> None:
    """List recent sessions."""
    from anton.memory.store import SessionStore

    settings = _get_settings(ctx)
    memory_dir = _history_directory(settings)
    store = SessionStore(memory_dir)

    sessions = store.list_sessions()
    if not sessions:
        console.print("[dim]No sessions found.[/]")
        return

    table = Table(title="Recent Sessions")
    table.add_column("ID", style="anton.cyan")
    table.add_column("Task")
    table.add_column("Status")
    table.add_column("Summary")

    for s in sessions:
        preview = s.get("summary_preview") or ""
        if len(preview) > 60:
            preview = preview[:60] + "..."
        table.add_row(s["id"], s.get("task", "")[:50], s.get("status", ""), preview)

    console.print(table)


@app.command("session")
def show_session(
    ctx: typer.Context,
    session_id: str = typer.Argument(..., help="Session ID to display"),
) -> None:
    """Show session details and summary."""
    from anton.memory.store import SessionStore

    settings = _get_settings(ctx)
    memory_dir = _history_directory(settings)
    store = SessionStore(memory_dir)

    session = store.get_session(session_id)
    if session is None:
        console.print(f"[red]Session {session_id} not found.[/]")
        raise typer.Exit(1)

    console.print(f"[bold]Session:[/] {session['id']}")
    console.print(f"[bold]Task:[/] {session.get('task', 'N/A')}")
    console.print(f"[bold]Status:[/] {session.get('status', 'N/A')}")

    summary = session.get("summary")
    if summary:
        console.print(f"\n[bold]Summary:[/]\n{summary}")


@app.command("learnings")
def list_learnings(ctx: typer.Context) -> None:
    """List all learnings with summaries."""
    from anton.memory.learnings import LearningStore

    settings = _get_settings(ctx)
    memory_dir = _history_directory(settings)
    store = LearningStore(memory_dir)

    items = store.list_all()
    if not items:
        console.print("[dim]No learnings recorded yet.[/]")
        return

    table = Table(title="Learnings")
    table.add_column("Topic", style="anton.cyan")
    table.add_column("Summary")

    for item in items:
        table.add_row(item["topic"], item["summary"])

    console.print(table)


@app.command("version")
def version() -> None:
    """Show Anton version."""
    console.print(f"Anton v{__version__}")


@app.command("connect")
def connect_data_source(
    ctx: typer.Context,
    slug: str = typer.Argument(
        default="", help="Existing connection slug to reconnect (e.g. postgres-mydb)."
    ),
) -> None:
    """Connect a database or API to the Local Vault.

    Pass an existing connection slug (e.g. postgres-mydb) to reconnect using
    stored credentials without re-entering them.  Use /edit to
    update credentials for an existing connection.
    """


    settings = _get_settings(ctx)
    _ensure_workspace(settings)
    _ensure_api_key(settings)

    llm_client = LLMClient.from_settings(settings)
    scratchpads = _build_scratchpad_manager(settings, llm_client)
    session = ChatSession(ChatSessionConfig(
        llm_client=llm_client,
        runtime_factory=get_runtime_factory(settings, cancel_ends_turn=False, inherit_server_env=True),
    ))

    async def _run() -> None:
        await handle_connect_datasource(
            console,
            scratchpads,
            session,
            datasource_name=slug or None,
        )
        await scratchpads.close_all()

    _run_and_close(_run())


@app.command("list")
def list_data_sources(ctx: typer.Context) -> None:
    """List all saved data source connections in the Local Vault."""
    handle_list_data_sources(console)


@app.command("edit")
def edit_data_source(
    ctx: typer.Context,
    name: str = typer.Argument(
        ..., help="Connection slug to edit (e.g. postgres-mydb)."
    ),
) -> None:
    """Edit credentials for an existing Local Vault connection."""

    settings = _get_settings(ctx)
    _ensure_workspace(settings)
    _ensure_api_key(settings)

    llm_client = LLMClient.from_settings(settings)
    scratchpads = _build_scratchpad_manager(settings, llm_client)
    session = ChatSession(ChatSessionConfig(
        llm_client=llm_client,
        runtime_factory=get_runtime_factory(settings, cancel_ends_turn=False, inherit_server_env=True),
    ))

    async def _run() -> None:
        await handle_connect_datasource(
            console,
            scratchpads,
            session,
            datasource_name=name,
        )
        await scratchpads.close_all()

    _run_and_close(_run())


@app.command("remove")
def remove_data_source(
    ctx: typer.Context,
    name: str = typer.Argument(
        ..., help="Connection slug to remove (e.g. postgres-mydb)."
    ),
) -> None:
    """Remove a saved connection from the Local Vault."""

    _run_and_close(handle_remove_data_source(console, name))


@app.command("test")
def test_data_source(
    ctx: typer.Context,
    name: str = typer.Argument(
        ..., help="Connection slug to test (e.g. postgres-mydb)."
    ),
) -> None:
    """Test a saved Local Vault connection using its test snippet."""
    settings = _get_settings(ctx)
    _ensure_workspace(settings)
    _ensure_api_key(settings)

    scratchpads = _build_scratchpad_manager(settings)

    async def _run() -> None:
        await handle_test_datasource(console, scratchpads, name)
        await scratchpads.close_all()

    _run_and_close(_run())
