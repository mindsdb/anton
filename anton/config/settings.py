from __future__ import annotations

import os
from pathlib import Path
from typing import NamedTuple

from pydantic import PrivateAttr, ValidationInfo, field_validator, model_validator

from anton.core.llm.endpoints import mindshub_url_over_https
from anton.core.settings import CoreSettings
from anton.utils.private_dir import OwnEntryCheck, anton_dir_refused, is_anton_dir, left_unread, refuse_anton_dir


def refuse_anton_dir_env(anton_dir: Path) -> None:
    """Keep `anton_dir/.env` out of every settings read from now on.

    The CLI calls it for a `.anton` it refused, such as one another account
    owns, before it builds `AntonSettings`: a `.env` there could set
    `PYTHONPATH` or a provider's base URL for the user's process. It is
    called for ``~/.cowork`` too, whose `.env` the chain also reads, and for
    a working folder in a folder Cowork keeps its data in (`_cowork_homes`),
    whose `.env` the chain reads by its relative name, when that file is not
    the user's (`leave_out_env_files_not_own`). The folder is recorded by its parent's
    real path plus its own name (`refuse_anton_dir`), so a home reached
    through ``/home -> /export/home`` or an 8.3 short name matches. A
    ``.anton`` that is itself a link is checked, and refused, on its own.
    When the working folder is the refused folder, or sits in it, the
    chain's relative ``.env`` stays out too (`_working_folder_env_left_out`).
    """
    refuse_anton_dir(anton_dir)
    _ENV_FILES[:] = _build_env_files()


class LeftOutEnvFile(NamedTuple):
    """A `.env` that `leave_out_env_files_not_own` left out of the chain, and why."""

    path: Path
    cause: OSError


def leave_out_env_files_not_own() -> list[LeftOutEnvFile]:
    """Leave each `.env` in the chain that is not the user's own file out of it, and say why for each.

    The chain reads ``~/.cowork/.env``, which Cowork keeps and anton never
    makes private, and an older build may have left ``~/.cowork`` where
    another account could write. A `.env` another account owns, or a link to
    one, could set a provider's base URL or key for the user's process, so it
    is left out (`refuse_anton_dir_env`), and so is one whose owner couldn't
    be read (`OwnEntryCheck`). A file with a second name is left as it is:
    its folder is not anton's to change. Each `.anton/.env` in the chain is
    checked the same way. Its folder gets the full check from the caller
    first when the caller uses it: `anton.cli.main` checks ``~/.anton``, the
    working folder's ``.anton`` and a ``.anton`` the working folder is or
    sits in, and `anton.core.runtime._check_settings_folders` checks
    ``~/.anton`` and the workspace's. The working folder's own ``.env``, the
    relative name, is checked the same way where a folder anton or Cowork
    made holds it (`_checks_working_folder_env`). In any other folder it is a
    project's own file, as before. Callers run this before they build
    `AntonSettings`.

    A ``~/.anton/.env`` the check passes over (`left_unread`), such as
    root's file that the user can't read or that its group or others can
    write, as running anton with sudo can leave it, or a link of root's that
    leads nowhere anton takes, leaves the chain, under its own name and as
    the working folder's ``.env``, with no other entry added, and
    `anton.cli` names it with the other entries root left there. The folder
    is not refused.
    """
    left_out: list[LeftOutEnvFile] = []
    chain = list(_ENV_FILES)
    for name in chain:
        env_file = Path(name)
        if not env_file.is_absolute():
            if not _checks_working_folder_env(cwd=Path.cwd(), chain=chain):
                continue
            env_file = Path.cwd() / name
        try:
            OwnEntryCheck(folder=env_file.parent, shown_from=env_file.parent.parent, cut_names=False).require(env_file)
        except OSError as exc:
            refuse_anton_dir_env(env_file.parent)
            left_out.append(LeftOutEnvFile(path=env_file, cause=exc))
    _ENV_FILES[:] = [name for name in _ENV_FILES if not left_unread(Path.cwd() / name)]
    return left_out


def home_settings_unread() -> bool:
    """Whether this run may have missed settings saved in ``~/.anton/.env``.

    It has when the start refused ``~/.anton`` (`refuse_anton_dir_env`), with
    or without a ``.env`` there, and when it passed over that ``.env``
    (`left_unread`), such as root's file that the user can't read or that
    its group or others can write. An opt-out saved there, such as
    ``ANTON_ANALYTICS_ENABLED=false`` or ``ANTON_DISABLE_AUTOUPDATES=true``,
    went unread with it, so `anton.analytics.send_event` sends nothing and
    `anton.updater.check_and_update` doesn't check while this holds.
    """
    home_anton = Path.home() / ".anton"
    return anton_dir_refused(home_anton) or left_unread(home_anton / ".env")


def _checks_working_folder_env(*, cwd: Path, chain: list[str]) -> bool:
    """Whether `leave_out_env_files_not_own` checks ``cwd/.env``, the chain's relative entry, on its own.

    It does when ``cwd`` is a ``.anton`` (`is_anton_dir`), whose ``.env`` it
    then is, and when ``cwd`` is a folder Cowork keeps its data in
    (`_cowork_homes`) or sits in one, such as ``~/.cowork/shared-files`` or
    ``~/.cowork-preview/shared-files``: Cowork makes those folders, and an
    older build could leave them where another account could write. Each of
    ``cwd`` and its parents is compared with each such folder as files, so a
    working folder reached past the user's link to it matches. It doesn't
    when an absolute entry of ``chain`` sits in ``cwd``, as
    ``~/.cowork/.env`` does from ``~/.cowork``: that entry is the same file,
    which the loop checks under its absolute name, and a refusal of it
    leaves the relative name out too (`_working_folder_env_left_out`).
    """
    if any(_same_folder(cwd, Path(name).parent) for name in chain if Path(name).is_absolute()):
        return False
    homes = _cowork_homes()
    return is_anton_dir(cwd) or any(_same_folder(folder, home) for folder in (cwd, *cwd.parents) for home in homes)


#: The folders in the user's home that Cowork's builds keep their data in:
#: ``.cowork`` for released builds, and ``.cowork-<kind>`` for the dev,
#: preview and staging ones. cowork's ``CHANNELS[*].homeDirName``
#: (src/main/channels.ts) holds the same names.
COWORK_HOME_NAMES = (".cowork", ".cowork-dev", ".cowork-preview", ".cowork-stable")


def _cowork_homes() -> list[Path]:
    """The folders Cowork keeps its data in: each of `COWORK_HOME_NAMES` in the home folder, and ``COWORK_HOME``.

    Cowork passes a dev, preview or staging build's home to its server as
    ``COWORK_HOME``, and an account's own root, which sits inside one, the
    same way. Only an absolute ``COWORK_HOME`` is taken.
    """
    homes = [Path.home() / name for name in COWORK_HOME_NAMES]
    configured = Path(os.environ.get("COWORK_HOME", "")).expanduser()
    if configured.is_absolute():
        homes.append(configured)
    return homes


def _build_env_files() -> list[str]:
    """Build .env loading chain: cwd/.env -> .anton/.env -> ~/.anton/.env
    -> ~/.cowork/.env. Later files win, so the consolidated ~/.cowork/.env
    takes precedence; ~/.anton/.env stays as a fallback for installs that
    haven't migrated yet.

    That ordering holds only AMONG THESE FILES. pydantic-settings ranks
    `os.environ` above every `env_file`, so anything promoted into the process
    environment outranks all four — including `Workspace.apply_env_to_process`,
    which copies a project's `.anton/.env` into `os.environ` at boot, and
    `Workspace.set_secret`, which sets the variable as a side effect of writing.
    Reading only the list below therefore predicts the wrong key whenever a
    promotion has happened (ENG-1424).

    The list is also built ONCE at import, from the files that existed then and
    against the then-current `Path.cwd()`. A file created later is not in the
    chain until something rebuilds it, and `--folder` does not re-evaluate it.

    A `.anton` the CLI refused (`refuse_anton_dir_env`), such as one another
    account owns, keeps its `.env` out of the chain, and so do a
    ``~/.cowork/.env`` that is not the user's (`leave_out_env_files_not_own`)
    and a ``~/.anton/.env`` the check passed over (`left_unread`), such as
    root's file that the user can't read or that its group or others can
    write, under its own name and, from the home folder, as the working
    folder's ``.anton/.env``. The working folder's own ``.env``, the
    relative name, stays out where it is such a folder's `.env`
    (`_working_folder_env_left_out`).
    """
    left_out_here = _working_folder_env_left_out(Path.cwd()) or left_unread(Path.cwd() / ".env")
    files: list[str] = [] if left_out_here else [".env"]
    local_env = Path.cwd() / ".anton" / ".env"
    if local_env.is_file() and not anton_dir_refused(local_env.parent) and not left_unread(local_env):
        files.append(str(local_env))
    user_env = Path("~/.anton/.env").expanduser()
    if user_env.is_file() and not anton_dir_refused(user_env.parent) and not left_unread(user_env):
        files.append(str(user_env))
    cowork_env = Path("~/.cowork/.env").expanduser()
    if cowork_env.is_file() and not anton_dir_refused(cowork_env.parent):
        files.append(str(cowork_env))
    return files


def _working_folder_env_left_out(cwd: Path) -> bool:
    """Whether the chain leaves out ``.env``, which pydantic reads in the working folder ``cwd``.

    In a folder the start refused (`refuse_anton_dir_env`), or in any folder
    inside one, that file is a file of the refused folder's, so it is left
    out. Such a folder is ``~/.anton`` or a project's ``.anton`` another
    account owns, a ``~/.cowork`` whose ``.env`` is not the user's, or a
    working folder in a folder Cowork keeps its data in (`_cowork_homes`)
    whose ``.env`` is not the user's. A
    refused ``~/.anton`` or ``~/.cowork`` is also compared as files, so a
    working folder reached past the user's link to it matches.
    """
    data_folders = (Path("~/.anton").expanduser(), Path("~/.cowork").expanduser())
    refused = [folder for folder in data_folders if anton_dir_refused(folder)]
    return any(
        anton_dir_refused(folder) or any(_same_folder(folder, other) for other in refused)
        for folder in (cwd, *cwd.parents)
    )


def _same_folder(first: Path, second: Path) -> bool:
    """Whether two paths name the same folder, however either reaches it; False when either is missing."""
    try:
        return os.path.samefile(first, second)
    except (OSError, RuntimeError):
        return False


_ENV_FILES = _build_env_files()


class AntonSettings(CoreSettings):
    model_config = {"env_prefix": "ANTON_", "env_file": _ENV_FILES, "env_file_encoding": "utf-8", "extra": "ignore"}

    planning_provider: str = "anthropic"
    planning_model: str = "claude-sonnet-4-6"
    coding_provider: str = "anthropic"
    coding_model: str = "claude-haiku-4-5-20251001"

    @field_validator(
        "planning_provider", "coding_provider", "router_provider", mode="before"
    )
    @classmethod
    def _map_minds_cloud_to_openai_compatible(cls, v: object) -> object:
        """MindsHub is an OpenAI-compatible endpoint, so the CLI serves it via
        the ``openai-compatible`` provider (creds/base derived from the minds_*
        fields in ``model_post_init``). The desktop app and the consolidated
        ``~/.cowork/.env`` use the first-class provider name ``minds-cloud``,
        which the CLI's ``LLMClient`` registry has no entry for — so a shared
        config crashed the CLI with ``Unknown planning provider: minds-cloud``.
        Normalise it here so both names resolve to the same working provider
        (ENG-655). Tolerant of case, surrounding whitespace, and the underscore
        spelling.

        Covers ``router_provider`` too: ``LLMClient.from_settings`` validates the
        router role identically, so without this a shared ``minds-cloud`` config
        would re-crash with ``Unknown router provider: minds-cloud``. Keep every
        provider field in this decorator's list.
        """
        if isinstance(v, str) and v.strip().lower().replace("_", "-") == "minds-cloud":
            return "openai-compatible"
        return v

    # Opaque reasoning-effort level (e.g. "low" | "medium" | "high" | "xhigh" |
    # "max"), forwarded to the provider in its native shape when set. None means
    # the provider's own default. The value is validated by the upstream
    # router/provider, not here.
    #
    # NOTE: effort only applies to reasoning-capable models. Anthropic returns a
    # 400 for `effort` on Haiku 4.5 / Sonnet 4.5 — including the default
    # `coding_model` above — so it needs an Opus-4.5+/Sonnet-4.6-class model; the
    # OpenAI `reasoning_effort` likewise needs a reasoning model (o-series / GPT-5
    # class). Set these only when the corresponding model supports it.
    planning_reasoning_effort: str | None = None
    coding_reasoning_effort: str | None = None

    # Router role (ENG-648) — the cheap model that runs history summarization
    # (and, later, per-turn respond-vs-delegate gating). Unset falls back to
    # the coding provider/model.
    router_provider: str | None = None
    router_model: str | None = None

    # Image role (ENG-4024) — the model the `generate_image` tool and the
    # scratchpad's `generate_image()` ask for (ANTON_IMAGE_MODEL). It has no
    # provider of its own: images go to the OpenAI images API on the endpoint
    # and key of a role already on MindsHub or OpenAI. Unset resolves per call:
    # on MindsHub, the alias its catalogue marks `default_for: ["image"]`; else
    # `anton.core.llm.images.DEFAULT_IMAGE_MODEL`.
    image_model: str | None = None

    max_tokens: int = 8192  # max output tokens per LLM call

    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    openai_api_version: str | None = None  # Azure api-version query param

    # Web tools — on by default. For LLM providers that ship native server-side
    # web search/fetch (Anthropic, OpenAI, mdb.ai passthrough), the tools execute
    # inside the provider on the user's existing key. For generic
    # openai-compatible endpoints, web_search needs an external provider key
    # (Exa or Brave); web_fetch always falls back to stdlib HTTP.
    web_search_enabled: bool = True
    web_fetch_enabled: bool = True
    # False: the agent answers from the connected data only — see
    # ChatSessionConfig.internet_research_enabled.
    internet_research_enabled: bool = True

    # Case 3 fallback — only consulted when the LLM provider lacks native web
    # search and the user is on a generic OpenAI-compatible endpoint.
    external_search_provider: str | None = None  # "exa" | "brave" | None
    exa_api_key: str | None = None
    brave_api_key: str | None = None

    skills_root: Path | None = None
    # Read-only skill roots the host ships alongside its own tools (ENG-764).
    # Take precedence over anton's built-ins; user skills still shadow them.
    skills_extra_roots: list[Path] | None = None
    # Folders whose skills marked `applies_to: artifacts` an artifact build
    # follows without a recall, named by the host per turn. anton's built-ins
    # are always followed. None: the host named none, so a session with
    # extra roots (a host's) follows only the built-ins, and one without (the
    # CLI) also follows `skills_root`. See `SkillStore.list_for_artifacts`.
    skills_artifact_roots: list[Path] | None = None
    # Staging area for skills the agent builds, drained by the host at end of
    # turn. Unset means the agent gets no skill-authoring tool:
    # - a host with no drafts area has nowhere to put a built skill
    # - a host that stages drafts its own way registers its own tool instead,
    #   and two tools of one name would silently shadow each other
    skill_drafts_root: Path | None = None

    memory_enabled: bool = True
    # TODO: Calling this memory_dir is a bit misleading, because there are other directories that live here
    memory_dir: str = ".anton"

    context_dir: str = ".anton/context"

    # Project-visible directory where user-facing artifacts (HTML
    # apps, docs, datasets, etc.) live. One subfolder per artifact,
    # each carrying a `metadata.json` and a `README.md` rendered
    # from it. Replaces the legacy `output_dir = ".anton/output"`
    # setting — anton-core no longer auto-migrates; users move
    # their old `.anton/output/` files manually if they want them
    # tracked under the new model.
    artifacts_dir: str = "artifacts"

    memory_mode: str = "autopilot"  # autopilot | copilot | off

    episodic_memory: bool = True  # episodic memory archive — on by default

    proactive_dashboards: bool = False  # when True, build HTML dashboards; when False, CLI output only

    # "Do first, ask later": act on reasonable defaults and surface assumptions
    # inline instead of stopping to ask. False = cautious ask-first discipline.
    act_first: bool = True

    # False drops the DIRECT REPORTS path from the prompts and tool texts, so
    # every web artifact goes through `generate_artifact`.
    direct_reports: bool = True

    disable_autoupdates: bool = False

    terms_consent: bool = False
    first_run_done: bool = False

    # Analytics — anonymous usage events (set ANTON_ANALYTICS_ENABLED=false to opt out)
    analytics_enabled: bool = True
    analytics_url: str = "https://x6nik28qi6.execute-api.us-east-2.amazonaws.com/default/zoomInfoCollector"

    # PostHog direct sink. Events named in `analytics._POSTHOG_EVENTS` post here;
    # everything else goes through `analytics_url`. The routing rule and each
    # sink's behaviour are documented in one place — `anton/analytics.py` — and
    # deliberately not repeated here, so a change of collector cannot leave a
    # stale description of one behind in the settings file.
    #
    # `posthog_key` is a PostHog *project* token, not a credential in the usual
    # sense: it is write-only (it can send events and cannot read a single row)
    # and is already served publicly in the console's JavaScript bundle, so
    # carrying it here discloses nothing new.
    #
    # Baked rather than env-only on purpose. anton runs inside cowork-server on
    # machines we do not configure, so requiring a host to supply the key would
    # make the sink fail the exact way this change exists to prevent: silently,
    # with nothing reporting it. Set `ANTON_POSTHOG_KEY` to re-point it, or to
    # "" to disable the direct sink.
    posthog_host: str = "https://us.i.posthog.com"
    posthog_key: str = "phc_ypFMKbvAwRsLuDCToox2AkEg5wx6ReBfkyi3kX2zw6VK"

    # Names the deployment that sent an event (`prod`, `staging`, `dev`, ...).
    # Set by the host that knows it; empty wherever none does, such as the CLI,
    # so empty means "unknown", never "prod".
    deployment_env: str = ""

    # Minds datasource integration
    minds_api_key: str | None = None
    minds_url: str = "https://mdb.ai"
    minds_mind_name: str | None = None
    minds_datasource: str | None = None
    minds_datasource_engine: str | None = None
    minds_ssl_verify: bool = True

    # Publish service
    publish_url: str = "https://view.mindshub.ai"

    backend: str = "local"  # local | remote

    @field_validator("backend", mode="after")
    @classmethod
    def _validate_backend(cls, v: str, info: ValidationInfo) -> str:
        if v == "remote" and (not info.data.get("minds_url") or not info.data.get("minds_api_key")):
            raise ValueError("Minds URL and API key are required for remote backend")
        return v

    @field_validator("minds_ssl_verify", mode="before")
    @classmethod
    def _parse_minds_ssl_verify(cls, v):
        if isinstance(v, str) and v.strip() == "":
            return True
        return v

    def model_post_init(self, __context) -> None:
        """Derive openai vars from minds credentials when appropriate, move MindsHub URLs to https, then the decisions model."""
        self._derive_openai_from_minds()
        # Both URLs move together, because _resolve_openai_compatible_flavor
        # (anton/core/llm/client.py) compares openai_base_url with minds_url,
        # scheme included.
        if self.minds_url:
            self.minds_url = mindshub_url_over_https(url=self.minds_url)
        if self.openai_base_url:
            self.openai_base_url = mindshub_url_over_https(url=self.openai_base_url)
        if self.decisions_model is None:
            from anton.core.llm.jev import default_decisions_model

            self.decisions_model = default_decisions_model(self)

    def _derive_openai_from_minds(self) -> None:
        if (
            self.minds_api_key
            and not self.openai_api_key
            and (self.planning_provider == "openai-compatible" or self.coding_provider == "openai-compatible")
        ):
            self.openai_api_key = self.minds_api_key
            if not self.openai_base_url:
                # Host-aware base URL: api.mindshub.ai serves the
                # OpenAI-compatible API at /v1, the legacy mdb.ai host at
                # /api/v1. The previous hardcoded /api/v1 was correct only
                # for mdb.ai and produced a wrong endpoint for mindshub
                # (ENG-436). Mirrors cowork-server's minds_chat_base_url.
                base = self.minds_url.rstrip("/")
                if base.endswith("/v1"):
                    self.openai_base_url = base
                elif "mdb.ai" in base:
                    self.openai_base_url = f"{base}/api/v1"
                else:
                    self.openai_base_url = f"{base}/v1"

    _workspace: Path = PrivateAttr(default=None)

    @property
    def effective_memory_mode(self) -> str:
        """The mode the cortex runs in: `memory_mode`, or "off" when
        `memory_enabled` is false, so a disabled memory writes nothing."""
        return self.memory_mode if self.memory_enabled else "off"

    @property
    def workspace_path(self) -> Path:
        """Return the resolved workspace root (parent of .anton/)."""
        if self._workspace is not None:
            return self._workspace
        return Path.cwd()

    def resolve_workspace(self, folder: str | None = None) -> None:
        """Resolve all relative paths against the workspace base directory.

        Args:
            folder: Optional explicit folder path. Defaults to cwd.
        """
        base = Path(folder).resolve() if folder else Path.cwd()
        self._workspace = base

        # Convert relative paths to absolute under base
        if not Path(self.memory_dir).is_absolute():
            memory_root = base / self.memory_dir
            self.memory_dir = str(memory_root)
        else:
            memory_root = Path(self.memory_dir)

        if not Path(self.context_dir).is_absolute():
            self.context_dir = str(base / self.context_dir)
        if not Path(self.artifacts_dir).is_absolute():
            self.artifacts_dir = str(memory_root / self.artifacts_dir)
