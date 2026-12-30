from __future__ import annotations

from pathlib import Path

from pydantic import Field, PrivateAttr, ValidationInfo, field_validator, model_validator

from anton.core.llm.endpoints import mindshub_url_over_https
from anton.core.settings import CoreSettings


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
    """
    files: list[str] = [".env"]
    local_env = Path.cwd() / ".anton" / ".env"
    if local_env.is_file():
        files.append(str(local_env))
    user_env = Path("~/.anton/.env").expanduser()
    if user_env.is_file():
        files.append(str(user_env))
    cowork_env = Path("~/.cowork/.env").expanduser()
    if cowork_env.is_file():
        files.append(str(cowork_env))
    return files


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
    # Video role (ENG-6075): the model the scratchpad's `generate_video()`
    # asks for (ANTON_VIDEO_MODEL), on the MindsHub videos API of the coding
    # endpoint. No default: unset, the helper is not offered.
    video_model: str | None = None
    # The video profile (ENG-6075): generate_video()'s defaults when a call
    # names none (ANTON_VIDEO_DURATION, _RATIO, _RESOLUTION, _MODERATION). The
    # host's settings fill them; unset, the pad's own defaults apply.
    video_duration: int | None = None
    video_ratio: str | None = None
    video_resolution: str | None = None
    video_moderation: str | None = None
    # Generated audio (ENG-6108): the models the scratchpad's generate_music(),
    # generate_sfx() and speak() ask for, on the MindsHub audio API of the coding
    # endpoint, and the remembered voice (id and name). No defaults: unset, a helper
    # is not offered. A host may give them as ANTON_AUDIO_MUSIC_MODEL, _SFX_MODEL,
    # _VOICEOVER_MODEL and ANTON_VOICEOVER_VOICE, _VOICE_NAME instead
    # (anton.core.llm.audio.PROFILE_KEYS).
    music_model: str | None = None
    sound_effects_model: str | None = None
    voiceover_model: str | None = None
    voiceover_voice: str | None = None
    voiceover_voice_name: str | None = None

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
    # An Exa-compatible server to search instead of Exa (ENG-6076); its
    # `/search` endpoint takes Exa's request. Env ANTON_EXA_BASE_URL.
    # Unset reads as Exa's own (`web_tools.EXA_DEFAULT_BASE_URL`), through the validator.
    exa_base_url: str | None = Field(default=None, validate_default=True)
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

    # Proactive mode (ENG-5349): after real work, end with one short offer of
    # the obvious next step, and steer a new person toward making something.
    # Off here (standalone anton, benchmarks); cowork-server turns it on.
    proactive_mode: bool = False

    # False drops the DIRECT REPORTS path from the prompts and tool texts, so
    # every web artifact goes through `generate_artifact`.
    direct_reports: bool = True

    # True sends the lean system prompt and short tool descriptions: general
    # guidance cut to a short header, the artifact sections and every tool kept.
    lean_prompt: bool = False

    disable_autoupdates: bool = False

    terms_consent: bool = False
    first_run_done: bool = False

    # Set ANTON_ANALYTICS_ENABLED=false to stop the agent's usage events.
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

    @field_validator("exa_base_url", mode="before")
    @classmethod
    def _exa_base_url_is_http(cls, v):
        """Exa's own URL for an unset, blank or non-http(s) value: a bad setting
        must not break startup, and searches then go where they went before."""
        from anton.core.tools.web_tools import exa_base_url

        return exa_base_url(v)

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
