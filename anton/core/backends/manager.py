"""ScratchpadManager — lifecycle manager for named scratchpad runtimes."""

from __future__ import annotations

import inspect
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from anton.core.artifacts.preview_policy import DEFAULT as DEFAULT_PREVIEW_POLICY, PreviewPolicy
from anton.core.backends.base import ApiKeySupplier, Cell, ScratchpadRuntime, ScratchpadRuntimeFactory
from anton.core.backends.sandbox import CellSandbox
from anton.core.backends.seatbelt import SeatbeltSandbox
from anton.core.datasources.data_vault import DataVault
from anton.utils.nofollow import opened_dir_nofollow, read_text_nofollow, replace_text_nofollow

if TYPE_CHECKING:
    from anton.core.tools.web_tools import ExternalSearch

logger = logging.getLogger(__name__)

_AGENT_PADS_FILE = "_agent_pads.json"

# Set once a factory without internet_research_enabled was warned about: hosts
# build a manager for every message, and the factory doesn't change.
_warned_no_internet_research_kwarg = False


class _PathStamp(NamedTuple):
    """A sys.path entry and its mtime, or None when it cannot be stat'ed."""

    entry: str
    mtime_ns: int | None


@dataclass(frozen=True)
class _PackageProbe:
    """One probe's distribution names and the sys.path state they were read from."""

    stamps: tuple[_PathStamp, ...]
    names: tuple[str, ...]


# A host that builds a ChatSession per turn (cowork-server) builds a manager,
# and so a probe, per turn, and importlib.metadata re-reads every installed
# distribution's METADATA on each call. The last probe is reused while
# `_sys_path_stamps()` is unchanged.
_last_probe: _PackageProbe | None = None


def _sys_path_stamps() -> tuple[_PathStamp, ...]:
    """sys.path with each entry's mtime.

    Installers add or remove a whole *.dist-info directory in a sys.path entry,
    which moves that entry's mtime. importlib.metadata keys its own listing of
    each entry on the same mtime (FastPath.lookup), so a probe keyed on it sees
    every install and removal a fresh probe would.
    """
    stamps: list[_PathStamp] = []
    for entry in sys.path:
        try:
            mtime_ns: int | None = os.stat(entry or ".").st_mtime_ns
        except OSError:
            mtime_ns = None
        stamps.append(_PathStamp(entry, mtime_ns))
    return tuple(stamps)


class ScratchpadManager:
    """Manages named scratchpad runtime instances."""

    def __init__(
        self,
        runtime_factory: ScratchpadRuntimeFactory,
        coding_provider: str,
        coding_model: str,
        coding_api_key: str,
        coding_base_url: str,
        cells: list[Cell] | None = None,
        workspace_path: Path | None = None,
        session_id: str | None = None,
        data_vault: DataVault | None = None,
        workspace_env_overlay: dict[str, str] | None = None,
        cell_sandbox: CellSandbox | None = None,
        seatbelt_sandbox: SeatbeltSandbox | None = None,
        coding_api_key_supplier: ApiKeySupplier | None = None,
        coding_flavor: str | None = None,
        internet_research_enabled: bool = True,
        classify_enabled: bool = True,
        scratchpad_web_search_enabled: bool = True,
        image_model: str | None = None,
        video_model: str | None = None,
        *,
        usage_provider: str | None = None,
        cell_working_directory: Path | None = None,
        worktree_dirs: tuple[Path, ...] = (),
        artifacts_dir: Path | None = None,
        output_dir: Path | None = None,
        artifact_staging_root: Path | None = None,
        preview_policy: PreviewPolicy = DEFAULT_PREVIEW_POLICY,
        audio_profile: dict | None = None,
        external_search: ExternalSearch | None = None,
    ) -> None:
        self._pads: dict[str, ScratchpadRuntime] = {}
        self._runtime_factory = runtime_factory
        self._usage_provider = usage_provider
        self._coding_provider = coding_provider
        self._coding_model = coding_model
        self._coding_api_key = coding_api_key
        self._coding_api_key_supplier = coding_api_key_supplier
        self._coding_base_url = coding_base_url
        self._coding_flavor = coding_flavor
        self._cells = cells
        self._workspace_path = workspace_path
        if cell_working_directory is not None:
            if not cell_working_directory.is_absolute():
                raise ValueError("cell_working_directory must be an absolute path")
            if not all(
                self._factory_names_kwarg(runtime_factory, kwarg)
                for kwarg in ("cell_working_directory", "artifacts_dir", "output_dir")
            ):
                raise TypeError("this scratchpad runtime factory does not support cell_working_directory")
        self._cell_working_directory = cell_working_directory
        self._artifacts_dir = artifacts_dir
        self._output_dir = output_dir
        if worktree_dirs and cell_working_directory is None:
            raise ValueError("worktree_dirs requires cell_working_directory")
        if any(not path.is_absolute() for path in worktree_dirs):
            raise ValueError("worktree_dirs must contain absolute paths")
        self._worktree_dirs = (
            tuple(dict.fromkeys((cell_working_directory, *worktree_dirs))) if cell_working_directory else ()
        )
        # Conversation id, forwarded to each runtime so its namespace snapshot is
        # scoped per conversation (ENG-1124).
        self._session_id = session_id
        self._data_vault = data_vault
        self._workspace_env_overlay = workspace_env_overlay
        # Only pass `session_id` to factories that accept it. A default on the Protocol
        # does not adapt an existing callable, so passing it unconditionally raises
        # `TypeError: unexpected keyword argument` for an out-of-tree factory written
        # against the previous signature. Same signature-probe pattern cowork-server
        # uses to stay compatible with older anton builds. Resolved once, not per call.
        self._factory_takes_session_id = self._probe_factory_kwarg(
            runtime_factory, "session_id"
        )
        self._factory_takes_scratchpad_ds_env = self._probe_factory_kwarg(
            runtime_factory, "scratchpad_ds_env"
        )
        self._factory_takes_workspace_env_overlay = self._probe_factory_kwarg(
            runtime_factory, "workspace_env_overlay"
        )
        self._factory_takes_api_key_supplier = self._probe_factory_kwarg(
            runtime_factory, "coding_api_key_supplier"
        )
        self._factory_takes_coding_flavor = self._probe_factory_kwarg(
            runtime_factory, "coding_flavor"
        )
        self._internet_research_enabled = internet_research_enabled
        self._factory_takes_internet_research = self._probe_factory_kwarg(
            runtime_factory, "internet_research_enabled"
        )
        # The image model the pads' generate_image() asks for; None leaves a
        # pad to resolve it itself (`anton.core.llm.images.resolve_image_model`).
        self._image_model = image_model.strip() if isinstance(image_model, str) and image_model.strip() else None
        self._factory_takes_image_model = self._probe_factory_kwarg(runtime_factory, "image_model")
        # The video model the pads' generate_video() asks for (ENG-6075); None
        # leaves the helper withheld unless the pad's env names one.
        self._video_model = video_model.strip() if isinstance(video_model, str) and video_model.strip() else None
        self._factory_takes_video_model = self._probe_factory_kwarg(runtime_factory, "video_model")
        # The audio models and default voice (ENG-6108), the pads' generate_music(), generate_sfx() and speak().
        self._audio_profile = dict(audio_profile or {})
        self._factory_takes_audio_profile = self._probe_factory_kwarg(runtime_factory, "audio_profile")
        self._artifact_staging_root = artifact_staging_root
        self._factory_takes_artifact_staging_root = self._probe_factory_kwarg(
            runtime_factory, "artifact_staging_root"
        )
        self._preview_policy = preview_policy
        self._factory_takes_preview_policy = self._probe_factory_kwarg(runtime_factory, "preview_policy")
        # The host's search provider for web_search() without native search (ENG-6076).
        self._external_search = external_search
        self._factory_takes_external_search = self._probe_factory_kwarg(runtime_factory, "external_search")
        # Only a runtime that names `image_model` (the local one) speaks the pad's image protocol.
        self.pads_offer_images = self._factory_names_kwarg(runtime_factory, "image_model")
        # The same runtime is the one whose `execute_streaming` takes `user_text`.
        self.pads_show_user_text = self.pads_offer_images
        # Only a runtime that names `video_model` speaks the pad's video protocol.
        self.pads_offer_videos = self._factory_names_kwarg(runtime_factory, "video_model")
        # And only one that names `audio_profile` speaks its audio protocol.
        self.pads_offer_audio = self._factory_names_kwarg(runtime_factory, "audio_profile")
        global _warned_no_internet_research_kwarg
        if (not internet_research_enabled and not self._factory_takes_internet_research
                and not _warned_no_internet_research_kwarg):
            _warned_no_internet_research_kwarg = True
            logger.warning(
                "this scratchpad runtime factory takes no internet_research_enabled, so "
                "its pads keep web_search() although internet research is off"
            )
        self._classify_enabled = classify_enabled
        self._factory_takes_classify = self._probe_factory_kwarg(runtime_factory, "classify_enabled")
        self._scratchpad_web_search_enabled = scratchpad_web_search_enabled
        self._factory_takes_web_search = self._factory_names_kwarg(
            runtime_factory, "scratchpad_web_search_enabled"
        )
        # Zero data retention requires web_search() gone, so like the sandbox policy it is never dropped.
        if not scratchpad_web_search_enabled and not self._factory_takes_web_search:
            raise TypeError(
                "web search is off (zero data retention), but this scratchpad runtime factory "
                "does not name a scratchpad_web_search_enabled parameter (e.g. the remote backend "
                "does not support it), so its pads would keep web_search()"
            )
        # Unlike the kwargs above, a policy is never dropped: a factory that
        # cannot take it would run agent code unlocked. It must name the
        # parameter, since a bare **kwargs can swallow it, and get_or_create
        # checks each runtime it builds reports the policy.
        if cell_sandbox is not None and not self._factory_names_kwarg(runtime_factory, "cell_sandbox"):
            raise TypeError(
                "this scratchpad runtime factory does not name a cell_sandbox parameter, so it "
                "cannot be trusted to run agent code under the sandbox policy"
            )
        self._cell_sandbox = cell_sandbox
        if seatbelt_sandbox is not None and cell_sandbox is not None:
            raise ValueError("a session runs agent code under one sandbox, not both")
        if seatbelt_sandbox is not None and not self._factory_names_kwarg(runtime_factory, "seatbelt_sandbox"):
            raise TypeError(
                "this scratchpad runtime factory does not name a seatbelt_sandbox parameter, so it "
                "cannot be trusted to run agent code under the desktop sandbox"
            )
        if cell_working_directory is not None and seatbelt_sandbox is not None:
            from dataclasses import replace
            from anton.core.backends.appcontainer import AppContainerSandbox

            if isinstance(seatbelt_sandbox, AppContainerSandbox):
                # The immutable configuration may be shared by sessions. Each
                # session holds its own lifetime marker for the shared SID.
                seatbelt_sandbox = replace(seatbelt_sandbox, private_dir=seatbelt_sandbox.account_dir)
        self._seatbelt_sandbox = seatbelt_sandbox
        self._available_packages: list[str] = self.probe_packages()

    @staticmethod
    def _probe_factory_kwarg(factory, name: str) -> bool:
        """Whether `factory` accepts keyword `name`. Assumes yes if unintrospectable."""
        try:
            params = inspect.signature(factory).parameters
        except (TypeError, ValueError):
            return True  # e.g. a C callable or a mock — let the call decide
        if name in params:
            return True
        return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())

    @staticmethod
    def _factory_names_kwarg(factory, name: str) -> bool:
        """Whether `factory` names keyword `name` in its signature. No if unintrospectable."""
        try:
            params = inspect.signature(factory).parameters
        except (TypeError, ValueError):
            return False
        param = params.get(name)
        return param is not None and param.kind in (
            inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD
        )

    @property
    def pads(self) -> dict[str, ScratchpadRuntime]:
        """Read-only view of the active scratchpad runtimes."""
        return self._pads

    @property
    def workspace_path(self) -> Path | None:
        """The project root where Anton keeps scratchpad state."""
        return self._workspace_path

    @property
    def cell_working_directory(self) -> Path | None:
        """Where cells resolve relative paths, including after a restart."""
        return self._cell_working_directory or self._workspace_path

    @property
    def worktree_dirs(self) -> tuple[Path, ...]:
        """Every checkout the host assigned, ``cell_working_directory`` first; empty without one."""
        return self._worktree_dirs

    @property
    def cell_sandbox(self) -> CellSandbox | None:
        """The sandbox policy every pad's agent code runs under, or None for none.

        The artifact verifier and the backend launcher read it off the pool.
        """
        return self._cell_sandbox

    @property
    def seatbelt_sandbox(self) -> SeatbeltSandbox | None:
        """The desktop's Seatbelt sandbox every pad's agent code runs under, or None."""
        return self._seatbelt_sandbox

    def _conversation_file(self, name: str) -> Path | None:
        """Where a per-conversation record named `name` is kept, or None.

        Sits inside the namespace-snapshot directory so it is scoped per conversation
        and reclaimed by the same cleanup (cowork-server prunes that directory on
        conversation delete). Names are underscore-prefixed so the `*.pkl` snapshot
        glob skips them.

        Returns None without a `session_id`, matching `snapshot_dir`, which refuses to
        hand out a directory at all when the conversation scope is unknown. That is also
        the behaviour these records want on their own terms: anything shared across
        unscoped conversations (bare CLI, tests) would pool their contents. Unscoped
        callers keep the previous in-memory-only behaviour.
        """
        if not self._session_id or not name or Path(name).name != name or name in {".", ".."}:
            return None
        try:
            from anton.core.backends.local import default_venvs_base, snapshot_dir

            workspace = self._workspace_path
            if self._seatbelt_sandbox is not None:
                from anton.core.artifacts.file_io import artifact_io_paths

                if workspace is None:
                    return None
                _, workspace = artifact_io_paths(Path(workspace), self._seatbelt_sandbox)
            base = snapshot_dir(default_venvs_base(workspace), self._session_id)
            return None if base is None else base / name
        except Exception:
            return None

    def read_conversation_text(self, name: str) -> str | None:
        """A per-conversation record's text, or None when there is none.

        Under a sandbox policy the record is read from the workspace root without
        following a link, as `write_conversation_text` writes it, so a linked folder or
        file never shows another person's record.
        """
        path = self._conversation_file(name)
        if path is None:
            return None
        try:
            if self._seatbelt_sandbox is not None:
                return read_text_nofollow(path.anchor, path)
            if self._cell_sandbox is not None and self._workspace_path is not None:
                return read_text_nofollow(self._workspace_path, path)
            return path.read_text(encoding="utf-8")
        except (OSError, ValueError):
            return None

    def write_conversation_text(self, name: str, text: str) -> None:
        """Replace a per-conversation record. Best-effort: a failed write is dropped."""
        path = self._conversation_file(name)
        if path is None:
            return
        try:
            # The snapshot folder sits in the project, which agent code can
            # write, so on Linux and macOS neither it nor the file may be a
            # link, and the file is written fresh and renamed in. Under a sandbox
            # policy no folder below the workspace may be one either; without
            # one, the sessions folder is opened as before, following a
            # linked `.anton`.
            if self._seatbelt_sandbox is not None:
                project = self._seatbelt_sandbox.project_dir
                parents = path.parent.relative_to(path.anchor).parts
                prefix = project.relative_to(project.anchor).parts
                with opened_dir_nofollow(path.anchor, parents, create=True, create_after=len(prefix)):
                    replace_text_nofollow(path.anchor, path, text)
                return
            if self._cell_sandbox is not None and self._workspace_path is not None:
                root = self._workspace_path
            else:
                root = path.parent.parent
            root.mkdir(parents=True, exist_ok=True)
            replace_text_nofollow(root, path, text, create_parents=True)
        except (OSError, ValueError):
            pass

    def agent_pads(self) -> set[str]:
        """Pad names the AGENT has exec'd in this conversation, including earlier turns.

        The single-scratchpad guard needs this. It originally consulted only an
        in-memory set on `ChatSession` — but cowork-server builds a fresh `ChatSession`
        (and so a fresh manager) per user message, and the agent switches pad names
        precisely *at* turn boundaries, so that set was always empty exactly when the
        guard needed it. It fired 0 times across 676 cells of a real session that
        accumulated 22 pad names (ENG-1124 Fix 5).

        Deliberately NOT derived from `self._pads` or from the snapshot files: both
        include system-created pads (the artifact backend launcher's slug pad), which
        must never count against the agent. Only names the guard explicitly recorded,
        so a pad only `run_command` has used is not here either.

        Under a sandbox policy the record is read from the workspace root without
        following a link, as `record_agent_pad` writes it, so a linked folder or
        file never shows another person's pad names.
        """
        text = self.read_conversation_text(_AGENT_PADS_FILE)
        if text is None:
            return set()
        try:

            names = json.loads(text)
            return {n for n in names if isinstance(n, str)} if isinstance(names, list) else set()
        except ValueError:
            return set()

    def record_agent_pad(self, name: str) -> None:
        """Remember that the agent exec'd `name`, so a later turn's guard can see it.

        Best-effort: losing this only returns the guard to its previous behaviour.
        """
        if not name:
            return

        current = self.agent_pads()
        if name not in current:
            self.write_conversation_text(_AGENT_PADS_FILE, json.dumps(sorted(current | {name})))

    @property
    def available_packages(self) -> list[str]:
        """Sorted list of installed package distribution names."""
        return self._available_packages

    @staticmethod
    def probe_packages() -> list[str]:
        """Return sorted list of installed package distribution names.

        These are the host interpreter's distributions on sys.path, not a
        scratchpad venv's. Reuses the last probe while sys.path and each
        entry's mtime are unchanged.
        """
        global _last_probe
        from importlib.metadata import distributions

        # Stamped before probing, so a change made during the probe is seen next time.
        stamps = _sys_path_stamps()
        probe = _last_probe
        if probe is None or probe.stamps != stamps:
            probe = _PackageProbe(
                stamps=stamps,
                names=tuple(sorted({d.metadata["Name"] for d in distributions()})),
            )
            _last_probe = probe
        return list(probe.names)

    def _derive_ds_env(self) -> dict[str, str] | None:
        """DS_* env values from the current vault state, fresh each call; None without a vault."""
        if self._data_vault is None:
            return None
        env: dict[str, str] = {}
        try:
            connections = self._data_vault.list_connections()
        except Exception:
            logger.debug("Could not list data vault connections", exc_info=True)
            return env
        for conn in connections:
            # Per-connection try/except so one bad record can't abort
            # building env for the rest.
            engine = conn.get("engine")
            name = conn.get("name")
            if not (engine and name):
                continue
            try:
                env.update(self._data_vault.env_for(engine, name) or {})
            except Exception:
                logger.debug(
                    "Could not build scratchpad env for %s/%s", engine, name, exc_info=True
                )
        return env

    async def get_or_create(
        self, name: str, *, ds_env_override: dict[str, str] | None = None
    ) -> ScratchpadRuntime:
        """Return existing pad or create one; ds_env_override overrides its DS_* env for the next restart."""
        if name not in self._pads:
            pad = self._runtime_factory(
                name=name,
                cells=self._cells,
                coding_provider=self._coding_provider,
                coding_model=self._coding_model,
                coding_api_key=self._coding_api_key,
                coding_base_url=self._coding_base_url,
                workspace_path=self._workspace_path,
                **({"cell_working_directory": self._cell_working_directory, "artifacts_dir": self._artifacts_dir,
                    "output_dir": self._output_dir}
                   if self._cell_working_directory is not None else {}),
                **({"session_id": self._session_id} if self._factory_takes_session_id else {}),
                **(
                    {"scratchpad_ds_env": self._derive_ds_env()}
                    if self._factory_takes_scratchpad_ds_env
                    else {}
                ),
                **(
                    {"workspace_env_overlay": self._workspace_env_overlay}
                    if self._factory_takes_workspace_env_overlay
                    else {}
                ),
                **(
                    {"coding_api_key_supplier": self._coding_api_key_supplier}
                    if self._factory_takes_api_key_supplier and self._coding_api_key_supplier is not None
                    else {}
                ),
                **(
                    {"coding_flavor": self._coding_flavor}
                    if self._factory_takes_coding_flavor and self._coding_flavor is not None
                    else {}
                ),
                **({"cell_sandbox": self._cell_sandbox} if self._cell_sandbox is not None else {}),
                **({"seatbelt_sandbox": self._seatbelt_sandbox} if self._seatbelt_sandbox is not None else {}),
                # Passed only when off, so a factory that predates it keeps working.
                **(
                    {"internet_research_enabled": False}
                    if not self._internet_research_enabled and self._factory_takes_internet_research
                    else {}
                ),
                **(
                    {"classify_enabled": False}
                    if not self._classify_enabled and self._factory_takes_classify
                    else {}
                ),
                **(
                    {"scratchpad_web_search_enabled": False}
                    if not self._scratchpad_web_search_enabled
                    else {}
                ),
                **(
                    {"image_model": self._image_model}
                    if self._factory_takes_image_model and self._image_model is not None
                    else {}
                ),
                **(
                    {"video_model": self._video_model}
                    if self._factory_takes_video_model and self._video_model is not None
                    else {}
                ),
                **(
                    {"audio_profile": self._audio_profile}
                    if self._factory_takes_audio_profile and self._audio_profile
                    else {}
                ),
                **(
                    {"artifact_staging_root": self._artifact_staging_root}
                    if self._factory_takes_artifact_staging_root and self._artifact_staging_root is not None
                    else {}
                ),
                **(
                    {"preview_policy": self._preview_policy}
                    if self._factory_takes_preview_policy and self._preview_policy != DEFAULT_PREVIEW_POLICY
                    else {}
                ),
                # Passed only when configured, so a factory that predates it keeps working.
                **(
                    {"external_search": self._external_search}
                    if self._factory_takes_external_search and self._external_search is not None
                    else {}
                ),
            )
            if self._usage_provider is not None:
                pad.usage_provider = self._usage_provider
            if self._seatbelt_sandbox is not None and getattr(pad, "seatbelt_sandbox", None) != self._seatbelt_sandbox:
                raise TypeError(
                    f"the scratchpad runtime built for {name!r} does not run under the desktop sandbox, "
                    "so it was not started"
                )
            if self._cell_sandbox is not None and getattr(pad, "cell_sandbox", None) != self._cell_sandbox:
                raise TypeError(
                    f"the scratchpad runtime built for {name!r} does not run under the session's "
                    "sandbox policy, so it was not started"
                )
            await pad.start()
            self._pads[name] = pad
        if ds_env_override is not None:
            self._pads[name].set_scratchpad_ds_env(ds_env_override)
        return self._pads[name]

    async def remove(self, name: str) -> str:
        """Kill and fully delete a scratchpad (including its persistent venv)."""
        pad = self._pads.pop(name, None)
        if pad is None:
            return f"No scratchpad named '{name}'."
        await pad.cleanup()
        return f"Scratchpad '{name}' removed."

    def list_pads(self) -> list[str]:
        return list(self._pads.keys())

    async def close_all(self) -> None:
        """Cleanup all scratchpads on session end."""
        for pad in self._pads.values():
            await pad.close()
        self._pads.clear()

    async def venv_python(self, name: str = "main") -> str | None:
        """Return the Python interpreter path of the named scratchpad.

        Provisions the scratchpad on demand so callers don't have to
        synchronize with whatever cell the LLM happens to be running.
        Returns None when the runtime can't expose a local interpreter
        (e.g. remote backends).
        """
        pad = await self.get_or_create(name)
        return pad.venv_python()
