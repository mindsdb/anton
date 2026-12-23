"""Shared ChatSession builder for any host (CoWork desktop, dispatch, CLI integrations).

Wraps the boilerplate that used to live inline in `anton-cowork/server/routes/anton_bridge.py`
so the same workspace + memory + vault wiring is reused by every host. Hosts customize
behavior via parameters (extra tools, system-prompt suffix, output-context template) rather
than forking the builder.

Public API:
    build_chat_session(...)        — async builder returning a ready ChatSession
    resolve_workspace_base(...)    — workspace path normalizer
    safe_redact_error(exc)         — error-message redactor that strips API keys
    AntonConfigurationError        — raise when setup is missing/invalid
    AntonRuntimeError              — raise when an Anton call fails after configuration is OK
"""
from __future__ import annotations

import atexit
import errno
import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)

REDACTED_ENV_KEYS: tuple[str, ...] = (
    "ANTON_ANTHROPIC_API_KEY",
    "ANTON_OPENAI_API_KEY",
    "ANTON_MINDS_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
)


class AntonConfigurationError(RuntimeError):
    """Setup is missing or invalid — Anton cannot run yet."""


class AntonRuntimeError(RuntimeError):
    """A real Anton call failed after configuration passed."""


def safe_redact_error(exc: Exception) -> str:
    """Stringify an exception, replacing any live API-key values with [redacted]."""
    message = str(exc).strip() or exc.__class__.__name__
    for key in REDACTED_ENV_KEYS:
        value = os.environ.get(key)
        if value:
            message = message.replace(value, "[redacted]")
    return message


def _check_settings_folders(*, base: Path) -> None:
    """Check each folder whose ``.env`` `AntonSettings` reads, for a host that asked for private folders.

    It runs before the settings are built, as the CLI's start runs its
    checks: ``~/.anton`` (`host_anton_home`) and the workspace's ``.anton``
    (`protect_anton_dir`) raise PrivateFolderRefused, naming the case, when
    either is refused. Any other ``.env`` in the chain that is not the user's
    own file, such as a ``~/.cowork/.env`` another account owns, is left out
    of it, with a warning (`leave_out_env_files_not_own`).
    """
    from anton.config.settings import leave_out_env_files_not_own
    from anton.utils.private_dir import host_anton_home
    from anton.workspace import protect_anton_dir

    host_anton_home()
    protect_anton_dir(base=base)
    for left_out in leave_out_env_files_not_own(refresh=True):
        logger.warning(
            "Left a settings file out of the settings",
            extra={
                "event": "settings_file_left_out",
                "reason": errno.errorcode.get(left_out.cause.errno or 0, "unknown"),
            },
        )


def resolve_workspace_base(workspace_path: Optional[str]) -> Path:
    """Normalize a user-provided workspace path; default to the current working directory."""
    if workspace_path:
        return Path(workspace_path).expanduser().resolve()
    return Path.cwd().resolve()


async def build_chat_session(
    *,
    session_id: str,
    workspace_path: Optional[str] = None,
    private_workspace: bool = False,
    model: Optional[str] = None,
    extra_tools: Optional[Sequence[Any]] = None,
    system_prompt_suffix: Optional[str] = None,
    harness: Optional[str] = None,
):
    """Build a ChatSession scoped to one workspace.

    Replicates the same wiring the Anton CLI uses: settings → workspace → LLM client →
    memory (cortex + episodes + history) → data vault env injection → ChatSession.
    Unlike the CLI, its cells get the allowlisted environment, so a workspace
    ``.env`` name off the allowlist does not reach them.

    Parameters
    ----------
    session_id
        Stable id used for episodic-memory resume + history-store load.
    workspace_path
        Project workspace root. None → current working directory.
    private_workspace
        Desktop hosts can opt in to user-only project permissions. Managed mounts retain their modes by default.
        All sessions in the process must choose the same policy because they share the home and its writers.
    model
        Override planning model on the resolved settings.
    extra_tools
        Tools added on top of the default Anton tool set (e.g. publishing, datasource connect).
        Hosts pass their own tool set; pass None for the bare default.
    system_prompt_suffix
        Free-form text appended to the system prompt. Hosts use this to nudge tone or
        describe their UI affordances. None → no suffix.
    harness
        Identifier for the host driving this session, forwarded to telemetry and to
        Langfuse tags/metadata. Hosts should set it — leaving it None is
        what made "which host produced this trace?" unanswerable, since an unset
        value could not be told apart from a host that simply never bothered. See
        `ChatSessionConfig.harness` for the values already in use.

    Returns
    -------
    anton.core.session.ChatSession
        Ready to call `turn_stream(text)`.
    """
    # Imports kept inside the function so this module is importable without anton's
    # heavy deps (typer, rich) at module load time.
    from anton.chat_session import build_runtime_context
    from anton.config.settings import AntonSettings
    from anton.context.self_awareness import SelfAwarenessContext
    from anton.core.llm.client import LLMClient
    from anton.core.memory.cortex import Cortex
    from anton.core.memory.episodes import EpisodicMemory
    from anton.core.memory.hippocampus import Hippocampus
    from anton.core.session import ChatSession, ChatSessionConfig, SystemPromptContext
    from anton.memory.history_store import HistoryStore
    from anton.utils.private_dir import holds_left_unread, host_anton_home, set_private_home
    from anton.workspace import Workspace

    try:
        from anton.core.datasources.data_vault import LocalDataVault
    except Exception:  # pragma: no cover — old Anton builds may not expose it
        LocalDataVault = None  # type: ignore[assignment]

    base = resolve_workspace_base(workspace_path)
    # A managed host keeps the operator's modes for the home, as it does for
    # the project (`private_workspace`); desktop hosts get a private home. The
    # other writers into ~/.anton (a custom engine, the default data vault,
    # the installation id) follow the same choice.
    set_private_home(enabled=private_workspace)
    if private_workspace:
        _check_settings_folders(base=base)
    settings = AntonSettings()
    settings.resolve_workspace(str(base))
    if model:
        settings.planning_model = model

    workspace = Workspace(base)
    workspace.initialize(private=private_workspace)
    workspace.apply_env_to_process()

    anton_dir = base / ".anton"
    output_dir = Path(settings.artifacts_dir)
    context_dir = Path(settings.context_dir)
    episodes_dir = anton_dir / "episodes"
    project_memory_dir = anton_dir / "memory"
    for directory in (output_dir, context_dir, episodes_dir, project_memory_dir):
        directory.mkdir(parents=True, exist_ok=True)

    llm_client = LLMClient.from_settings(settings)
    self_awareness = SelfAwarenessContext(context_dir)

    global_memory_dir = host_anton_home() / "memory"
    global_memory_dir.mkdir(parents=True, exist_ok=True)
    global_unread, project_unread = holds_left_unread(global_memory_dir), holds_left_unread(project_memory_dir)
    if global_unread or project_unread:
        # The check of ~/.anton passed over the folder, or a file in it, as
        # root's that the user can't read or that its group or others can
        # write, as the CLI's chat does (`anton.chat`): this session's memory
        # for that scope starts empty in a folder of its own, so none of
        # root's files is read or written.
        stand_in = Path(tempfile.mkdtemp(prefix="anton-memory-"))
        atexit.register(shutil.rmtree, stand_in, ignore_errors=True)
        if global_unread:
            global_memory_dir = stand_in
        if project_unread:
            project_memory_dir = stand_in
    cortex = Cortex(
        global_hc=Hippocampus(global_memory_dir),
        project_hc=Hippocampus(project_memory_dir),
        mode=settings.effective_memory_mode,
        llm_client=llm_client,
    )
    episodic = EpisodicMemory(episodes_dir, enabled=settings.episodic_memory)
    episodic.resume_session(session_id)
    history_store = HistoryStore(episodes_dir)
    initial_history = history_store.load(session_id)

    data_vault = LocalDataVault() if LocalDataVault is not None else None
    if data_vault is not None:
        try:
            # A prior build in this same long-lived process may have left
            # DS_* vars for a connection that's since been deleted/renamed.
            data_vault.clear_ds_env()
        except Exception:
            logger.debug("Could not clear Anton data vault env", exc_info=True)
        try:
            connections = data_vault.list_connections()
        except Exception:
            logger.debug("Could not list Anton data vault connections", exc_info=True)
            connections = []
        for conn in connections:
            # Per-connection try/except so one bad record can't abort
            # injecting env for the rest; engine/name are set before the try
            # so the except's own logging can't itself raise.
            engine = None
            name = None
            try:
                engine = conn.get("engine")
                name = conn.get("name")
                if not (engine and name):
                    continue
                data_vault.inject_env(engine, name)
            except Exception:
                logger.debug(
                    "Could not inject Anton data vault env for %s/%s",
                    engine, name, exc_info=True,
                )

    config = ChatSessionConfig(
        llm_client=llm_client,
        settings=settings,
        self_awareness=self_awareness,
        cortex=cortex,
        episodic=episodic,
        system_prompt_context=SystemPromptContext(
            runtime_context=build_runtime_context(settings),
            # SystemPromptContext.suffix is typed str (default ""), not
            # Optional — pass "" rather than None when no suffix was given,
            # or ChatSystemPromptBuilder.build()'s suffix.strip() crashes.
            suffix=system_prompt_suffix or "",
        ),
        output_dir=str(output_dir),
        workspace=workspace,
        data_vault=data_vault,
        initial_history=initial_history,
        history_store=history_store,
        session_id=session_id,
        harness=harness,
        proactive_dashboards=settings.proactive_dashboards,
        act_first=settings.act_first,
        proactive_mode=settings.proactive_mode,
        tools=list(extra_tools) if extra_tools else [],
    )
    return ChatSession(config)


__all__ = [
    "AntonConfigurationError",
    "AntonRuntimeError",
    "REDACTED_ENV_KEYS",
    "build_chat_session",
    "resolve_workspace_base",
    "safe_redact_error",
]
